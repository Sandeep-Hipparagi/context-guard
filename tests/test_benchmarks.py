"""Performance benchmark & regression gates for Context Guard Layer 1 and Layer 2."""

import statistics
import time

import pytest

from context_guard.compressors import ContextCompressor
from context_guard.evaluators import DeterministicEvaluator


def _build_realistic_session(turns: int = 20) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a senior systems engineer. Never use eval or pickle.",
        }
    ]
    for i in range(turns):
        messages.append(
            {
                "role": "user",
                "content": f"Turn {i}: Optimize service/router_{i}.py using FastAPI and Pydantic.",
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"Step {i}: Updated router_{i}.py with typed dependency injection, "
                    "async connection pooling, and structured health telemetry."
                ),
            }
        )
    return messages


def test_evaluator_latency_sla() -> None:
    """Verify Layer 1 DeterministicEvaluator stays well under 25ms p95 on 41-message session."""
    evaluator = DeterministicEvaluator()
    messages = _build_realistic_session(turns=20)
    pinned = ["Never use eval", "Never use pickle"]

    # Warmup
    evaluator.evaluate(messages, pinned_constraints=pinned)

    durations_ms: list[float] = []
    for _ in range(30):
        start = time.perf_counter()
        report = evaluator.evaluate(messages, pinned_constraints=pinned)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        durations_ms.append(elapsed_ms)
        assert report.estimated_tokens > 0

    p95_ms = statistics.quantiles(durations_ms, n=20)[18]
    assert p95_ms < 25.0, f"Layer 1 evaluator p95 regression: {p95_ms:.2f}ms >= 25ms"


@pytest.mark.asyncio
async def test_compressor_latency_sla() -> None:
    """Verify Layer 2 ContextCompressor stays well under 50ms p95 on 41-message session."""
    compressor = ContextCompressor(preserve_recent_turns=3)
    messages = _build_realistic_session(turns=20)

    # Warmup
    await compressor.compress(messages)

    durations_ms: list[float] = []
    for _ in range(20):
        start = time.perf_counter()
        compressed = await compressor.compress(messages)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        durations_ms.append(elapsed_ms)
        assert compressed.compressed_tokens <= compressed.original_tokens

    p95_ms = statistics.quantiles(durations_ms, n=20)[18]
    assert p95_ms < 50.0, f"Layer 2 compressor p95 regression: {p95_ms:.2f}ms >= 50ms"
