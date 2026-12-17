"""Property-based & fuzz tests verifying formal Context Guard invariants."""

import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from context_guard.compressors import (
    ContextCompressor,
    HeuristicLedgerExtractor,
    collapse_repeated_lines,
)
from context_guard.core.models import HealthStatus
from context_guard.evaluators import DeterministicEvaluator

MAX_EXAMPLES = int(os.getenv("HYPOTHESIS_MAX_EXAMPLES", "75"))

# Reusable strategies for adversarial, multimodal, and malformed conversation payloads
text_strategy = st.text(min_size=0, max_size=400)
role_strategy = st.one_of(
    st.sampled_from(["system", "user", "assistant", "developer", "tool", ""]),
    st.text(min_size=0, max_size=20),
)
content_part_strategy = st.one_of(
    text_strategy,
    st.fixed_dictionaries({"type": st.just("text"), "text": text_strategy}),
    st.fixed_dictionaries({"content": text_strategy}),
    st.none(),
)
content_strategy = st.one_of(
    text_strategy,
    st.lists(content_part_strategy, min_size=0, max_size=4),
    st.none(),
    st.integers(),
)
message_strategy = st.one_of(
    st.fixed_dictionaries({"role": role_strategy, "content": content_strategy}),
    st.dictionaries(st.text(max_size=12), st.one_of(st.text(max_size=50), st.none()), max_size=3),
    st.none(),
)
messages_strategy = st.lists(message_strategy, min_size=0, max_size=16)


@settings(max_examples=MAX_EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(
    messages=messages_strategy,
    constraints=st.one_of(st.none(), st.lists(st.text(max_size=80), max_size=5)),
)
def test_evaluator_formal_invariants_fuzz(
    messages: list[object],
    constraints: list[str] | None,
) -> None:
    """Verify TLA+ TypeInvariant and SafetyInvariants on arbitrary fuzz payloads."""
    evaluator = DeterministicEvaluator()
    report = evaluator.evaluate(messages, pinned_constraints=constraints)

    # Penalty bounds invariant
    assert 0 <= report.penalty_score <= 100
    assert report.estimated_tokens >= 0

    # Status classification threshold invariant
    if report.penalty_score < 25:
        assert report.status == HealthStatus.GREEN
    elif report.penalty_score <= 60:
        assert report.status == HealthStatus.YELLOW
    else:
        assert report.status == HealthStatus.RED

    # Penalty aggregation consistency
    raw_sum = sum(issue.penalty for issue in report.detected_issues)
    assert report.penalty_score == min(100, max(0, raw_sum))


@settings(max_examples=MAX_EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(raw_text=st.text(min_size=0, max_size=1000))
def test_strip_noise_idempotence(raw_text: str) -> None:
    """Verify strip_noise is idempotent: strip_noise(strip_noise(x)) == strip_noise(x)."""
    compressor = ContextCompressor()
    once = compressor.strip_noise(raw_text)
    twice = compressor.strip_noise(once)
    assert once == twice


@settings(max_examples=MAX_EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(lines=st.lists(st.text(max_size=80), min_size=0, max_size=30))
def test_collapse_repeated_lines_monotonic_and_safe(lines: list[str]) -> None:
    """Verify collapse_repeated_lines never explodes line counts or crashes."""
    text = "\n".join(lines)
    collapsed = collapse_repeated_lines(text, min_repeats=3)
    assert isinstance(collapsed, str)
    if text:
        assert len(collapsed.splitlines()) <= len(text.splitlines()) + 1


@pytest.mark.asyncio
@settings(
    max_examples=min(MAX_EXAMPLES, 50) if MAX_EXAMPLES <= 75 else MAX_EXAMPLES,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    messages=messages_strategy,
    preserve_turns=st.integers(min_value=-1, max_value=6),
    force_reset=st.booleans(),
)
async def test_compressor_state_ledger_invariants_fuzz(
    messages: list[object],
    preserve_turns: int,
    force_reset: bool,
) -> None:
    """Verify ContextCompressor turn-preservation, negative-compression guard, and reset rules."""
    compressor = ContextCompressor(preserve_recent_turns=preserve_turns)
    compressed = await compressor.compress(messages, force_reset=force_reset)

    assert compressed.original_tokens >= 0
    assert compressed.compressed_tokens >= 0
    assert 0.0 <= compressed.token_reduction_pct <= 100.0
    assert compressed.compression_ratio >= 0.0

    non_system_count = sum(
        1 for m in messages if isinstance(m, dict) and str(m.get("role", "") or "") != "system"
    )
    expected_preserved = min(non_system_count, max(0, preserve_turns))

    if compressed.compression_applied:
        assert len(compressed.recent_raw_turns) == expected_preserved
        if non_system_count > max(0, preserve_turns) or compressed.reset_forced:
            assert "[ACTIVE CONTEXT STATE LEDGER]" in compressed.state_ledger_markdown
        if not force_reset:
            assert compressed.compressed_tokens < compressed.original_tokens
    else:
        assert compressed.reset_forced is False
        assert compressed.skip_reason == "skipped_no_savings"
        assert len(compressed.recent_raw_turns) == non_system_count
        assert compressed.compressed_tokens == compressed.original_tokens
        assert compressed.state_ledger_markdown == ""

    formatted = compressor.format_for_inference(compressed)
    assert len(formatted) >= len(compressed.recent_raw_turns)


@pytest.mark.asyncio
@settings(max_examples=MAX_EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(
    rejected_tech=st.sampled_from(["Flask", "Django", "SQLite", "React", "Vue", "Docker"]),
    phrase_template=st.sampled_from(["don't use {term}", "avoid {term}", "no {term}"]),
)
async def test_rejected_term_never_leaks_into_active_state(
    rejected_tech: str,
    phrase_template: str,
) -> None:
    """Verify explicit user rejections purge the rejected term from Active State & technologies."""
    extractor = HeuristicLedgerExtractor()
    rejection = phrase_template.format(term=rejected_tech)
    history = [
        {"role": "user", "content": "Goal: Build a backend service using FastAPI."},
        {
            "role": "assistant",
            "content": (
                f"Using {rejected_tech}:\n\nfrom {rejected_tech.lower()} import {rejected_tech}\n"
                f"app = {rejected_tech}(__name__)"
            ),
        },
        {"role": "user", "content": f"Please {rejection}, use FastAPI instead."},
    ]

    ledger = await extractor.extract_ledger(history)
    rejected_lower = rejected_tech.lower()

    for k, v in ledger.active_state.items():
        assert k.lower() != rejected_lower
        if isinstance(v, list):
            assert all(str(item).lower() != rejected_lower for item in v)
        else:
            assert str(v).lower() != rejected_lower
