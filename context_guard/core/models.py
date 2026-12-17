"""Core data models for Context Guard health evaluation and state tracking."""

from collections.abc import Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class HealthStatus(str, Enum):
    """Context health status indicator."""

    GREEN = "🟢 Healthy"
    YELLOW = "🟡 Degraded"
    RED = "🔴 Critical"


class StateLedger(BaseModel):
    """Structured state ledger tracking goals, constraints, and progress."""

    pinned_goal: str
    hard_constraints: list[str] = Field(default_factory=list)
    active_state: dict[str, Any] = Field(default_factory=dict)
    pending_questions: list[str] = Field(default_factory=list)
    last_updated_turn: int = 0


class FailureModeDetail(BaseModel):
    """Details of a specific context failure mode detected during evaluation."""

    mode: str  # "poisoning", "distraction", "confusion", "clash"
    penalty: int
    description: str
    evidence: list[str] = Field(default_factory=list)


class HealthReport(BaseModel):
    """Comprehensive health assessment report of conversation context."""

    status: HealthStatus
    penalty_score: int = Field(ge=0, le=100)
    detected_issues: list[FailureModeDetail] = Field(default_factory=list)
    recommended_action: str
    estimated_tokens: int = Field(ge=0, default=0)


def extract_text_content(content: Any) -> str:
    """Extract clean string text from str, list of content parts/blocks, or None."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_val = item.get("text") or item.get("content") or ""
                if text_val:
                    parts.append(str(text_val))
        return " ".join(parts)
    return str(content)


def sanitize_messages(messages: Sequence[Any]) -> list[dict[str, str]]:
    """Normalize arbitrary message dicts into clean role/content string pairs."""
    sanitized: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        sanitized.append(
            {
                "role": str(msg.get("role", "") or ""),
                "content": extract_text_content(msg.get("content")),
            }
        )
    return sanitized


def estimate_tokens_fast(messages: Sequence[Any]) -> int:
    """Provide a fast heuristic token counter (~4 characters/token)."""
    if not messages:
        return 0
    total_chars = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "") or "")
        content_str = extract_text_content(msg.get("content"))
        total_chars += len(role) + len(content_str)
    return max(0, (total_chars + 3) // 4)
