"""State ledger extraction interfaces and implementations."""

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import ValidationError

from context_guard.core.models import StateLedger, extract_text_content

logger = logging.getLogger(__name__)

CONSTRAINT_PATTERN = re.compile(
    r"\b(?:don't|do not|never|must not|cannot|should not|"
    r"strict(?:ly)?|must have|forbidden to|avoid|no(?=\s+[A-Za-z0-9_]))\s+([^.,;\n]+)",
    re.IGNORECASE,
)

REJECTED_TERM_PATTERN = re.compile(
    r"\b(?:don't|do not|never|must not|cannot|should not|forbidden to|"
    r"avoid|stop|instead of|rather than|no(?=\s+[A-Za-z0-9_]))\s+"
    r"(?:use\s+|using\s+|import\s+|importing\s+|add\s+|adding\s+|do\s+|doing\s+)?"
    r"([A-Za-z0-9_\-\.]{2,})",
    re.IGNORECASE,
)

TECH_PATTERN = re.compile(
    r"\b(FastAPI|Flask|Django|React|Vue|Next\.js|Pytest|PostgreSQL|"
    r"Redis|Docker|Kubernetes|SQLite|Pydantic|SQLAlchemy|Uvicorn)\b",
    re.IGNORECASE,
)

CANONICAL_TECH_NAMES: dict[str, str] = {
    "fastapi": "FastAPI",
    "flask": "Flask",
    "django": "Django",
    "react": "React",
    "vue": "Vue",
    "next.js": "Next.js",
    "pytest": "Pytest",
    "postgresql": "PostgreSQL",
    "redis": "Redis",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "sqlite": "SQLite",
    "pydantic": "Pydantic",
    "sqlalchemy": "SQLAlchemy",
    "uvicorn": "Uvicorn",
}

FILE_PATH_PATTERN = re.compile(
    r"\b([a-zA-Z0-9_\-./\\]+\.(?:py|ts|js|json|html|css|yaml|yml|md|txt|sql))\b",
    re.IGNORECASE,
)

FENCED_CODE_BLOCK_PATTERN = re.compile(r"```[\s\S]*?```", re.MULTILINE)

CODE_SYNTAX_LINE_PATTERN = re.compile(
    r"^\s*(?:from\s+\S+\s+import\b|import\s+\S+|def\s+\w+|async\s+def\s+\w+|"
    r"class\s+\w+|return\b|@|#|//|/\*|\*)"
)

# Restrict to single-line horizontal whitespace so prose colons before newlines never match.
CONFIG_KEYVAL_PATTERN = re.compile(
    r"\b([a-zA-Z0-9_]{3,})[ \t]*[:=][ \t]*([a-zA-Z0-9_\-./:]+)",
)

IGNORED_KEYVAL_KEYS = {
    "http",
    "https",
    "true",
    "false",
    "none",
    "goal",
    "constraint",
    "pinned",
    "action",
    "status",
    "note",
    "warning",
    "error",
    "info",
    "debug",
}

IGNORED_KEYVAL_VALUES = {
    "from",
    "import",
    "return",
    "class",
    "def",
    "none",
    "true",
    "false",
}

REJECTED_STOP_WORDS = {
    "use",
    "using",
    "doing",
    "import",
    "importing",
    "that",
    "this",
    "it",
    "the",
    "a",
    "an",
    "any",
    "all",
    "more",
    "again",
    "anywhere",
    "here",
    "there",
    "code",
}


def _strip_code_blocks_and_syntax_lines(text: str) -> str:
    """Remove fenced code blocks and code statement lines before key-value extraction."""
    if not text:
        return ""
    without_fences = FENCED_CODE_BLOCK_PATTERN.sub(" ", text)
    kept_lines: list[str] = []
    for line in without_fences.splitlines():
        if CODE_SYNTAX_LINE_PATTERN.match(line):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def _extract_rejected_terms(
    hard_constraints: Sequence[str],
    history: Sequence[dict[str, Any]],
) -> set[str]:
    """Extract normalized lowercase terms explicitly rejected in constraints or user turns."""
    rejected: set[str] = set()
    sources: list[str] = list(hard_constraints)
    for msg in history:
        if str(msg.get("role", "") or "").lower().strip() == "user":
            sources.append(extract_text_content(msg.get("content")))

    for text in sources:
        for match in REJECTED_TERM_PATTERN.finditer(text):
            term = match.group(1).strip(".,;:!?\"'`()[]{}").lower()
            if len(term) >= 2 and term not in REJECTED_STOP_WORDS:
                rejected.add(term)
    return rejected


def _matches_rejected_term(candidate: str, rejected_terms: set[str]) -> bool:
    """Return True if candidate string matches or references any rejected term."""
    if not candidate or not rejected_terms:
        return False
    lowered = candidate.strip().lower()
    if lowered in rejected_terms:
        return True
    for term in rejected_terms:
        pattern = rf"(?:^|[^A-Za-z0-9_]){re.escape(term)}(?:$|[^A-Za-z0-9_])"
        if re.search(pattern, lowered):
            return True
    return False


def _sanitize_active_state(
    active_state: dict[str, Any],
    rejected_terms: set[str],
) -> dict[str, Any]:
    """Purge any active_state keys, values, or technologies matching rejected terms."""
    if not rejected_terms:
        return active_state

    sanitized: dict[str, Any] = {}
    for key, val in active_state.items():
        if _matches_rejected_term(str(key), rejected_terms):
            continue
        if isinstance(val, list):
            kept = [item for item in val if not _matches_rejected_term(str(item), rejected_terms)]
            if kept:
                sanitized[key] = kept
        elif not _matches_rejected_term(str(val), rejected_terms):
            sanitized[key] = val
    return sanitized


class BaseLedgerExtractor(ABC):
    """Abstract base class for state ledger extractors."""

    @abstractmethod
    async def extract_ledger(
        self,
        history: Sequence[dict[str, Any]],
        existing_ledger: StateLedger | None = None,
    ) -> StateLedger:
        """Extract or update a StateLedger from conversation history."""


class HeuristicLedgerExtractor(BaseLedgerExtractor):
    """Deterministic, zero-API-cost state ledger extractor using regex and heuristics."""

    async def extract_ledger(
        self,
        history: Sequence[dict[str, Any]],
        existing_ledger: StateLedger | None = None,
    ) -> StateLedger:
        """Extract state ledger deterministically without external LLM calls."""
        # 1. Goal extraction
        pinned_goal = existing_ledger.pinned_goal if existing_ledger else ""
        if not pinned_goal:
            # First user message is commonly the primary goal
            for msg in history:
                if msg.get("role") == "user" and msg.get("content"):
                    content_str = extract_text_content(msg.get("content"))
                    first_line = content_str.strip().split("\n")[0]
                    pinned_goal = first_line[:120].strip()
                    break

        # 2. Hard constraints
        hard_constraints: list[str] = (
            list(existing_ledger.hard_constraints) if existing_ledger else []
        )
        for msg in history:
            content = extract_text_content(msg.get("content"))
            for match in CONSTRAINT_PATTERN.finditer(content):
                constraint = match.group(0).strip()
                if len(constraint) > 5 and constraint not in hard_constraints:
                    hard_constraints.append(constraint[:100])

        # 3. Active state (ignoring code syntax and purging rejected patterns)
        active_state: dict[str, Any] = dict(existing_ledger.active_state) if existing_ledger else {}
        detected_tech_map: dict[str, str] = {}
        for existing_tech in active_state.get("technologies", []):
            tech_str = str(existing_tech)
            detected_tech_map[tech_str.lower()] = CANONICAL_TECH_NAMES.get(
                tech_str.lower(), tech_str
            )
        detected_files: set[str] = set(active_state.get("files", []))

        for msg in history:
            content = extract_text_content(msg.get("content"))
            for tech in TECH_PATTERN.findall(content):
                tech_key = tech.lower()
                detected_tech_map[tech_key] = CANONICAL_TECH_NAMES.get(tech_key, tech)
            for file_path in FILE_PATH_PATTERN.findall(content):
                detected_files.add(file_path)

            prose_only = _strip_code_blocks_and_syntax_lines(content)
            for line in prose_only.splitlines():
                for match in CONFIG_KEYVAL_PATTERN.finditer(line):
                    key, val = match.group(1), match.group(2)
                    # Skip function/constructor calls like `app = Flask(__name__)`
                    end_pos = match.end()
                    if end_pos < len(line) and line[end_pos] in "([{":
                        continue
                    if key.lower() in IGNORED_KEYVAL_KEYS or val.lower() in IGNORED_KEYVAL_VALUES:
                        continue
                    active_state[key] = val

        if detected_tech_map:
            active_state["technologies"] = sorted(detected_tech_map.values())
        if detected_files:
            active_state["files"] = sorted(detected_files)

        rejected_terms = _extract_rejected_terms(hard_constraints, history)
        active_state = _sanitize_active_state(active_state, rejected_terms)

        # 4. Pending questions / tasks
        pending_questions: list[str] = []
        user_msgs = [m for m in history if m.get("role") == "user" and m.get("content")]
        if user_msgs:
            last_content = extract_text_content(user_msgs[-1]["content"]).strip()
            triggers = ["what", "how", "why", "can", "could", "please"]
            if "?" in last_content or any(last_content.lower().startswith(w) for w in triggers):
                pending_questions.append(last_content.split("\n")[0][:120])

        return StateLedger(
            pinned_goal=pinned_goal or "Assist user with technical task",
            hard_constraints=hard_constraints[:10],
            active_state=active_state,
            pending_questions=pending_questions,
            last_updated_turn=len(history),
        )


class LLMLedgerExtractor(BaseLedgerExtractor):
    """LLM-backed state ledger extractor with automatic fallback to heuristics."""

    def __init__(
        self,
        completion_callable: Callable[[str], Awaitable[str]] | None = None,
        fallback_extractor: BaseLedgerExtractor | None = None,
    ) -> None:
        self.completion_callable = completion_callable
        self.fallback_extractor = fallback_extractor or HeuristicLedgerExtractor()

    async def extract_ledger(
        self,
        history: Sequence[dict[str, Any]],
        existing_ledger: StateLedger | None = None,
    ) -> StateLedger:
        """Attempt LLM extraction, falling back cleanly to heuristics on error."""
        if not self.completion_callable:
            return await self.fallback_extractor.extract_ledger(history, existing_ledger)

        existing_repr = existing_ledger.model_dump_json() if existing_ledger else "None"
        prompt = (
            "You are a state ledger extraction engine. Analyze the conversation history and output "
            "a valid JSON object adhering strictly to this schema:\n"
            "{\n"
            '  "pinned_goal": "string",\n'
            '  "hard_constraints": ["string"],\n'
            '  "active_state": {"key": "value"},\n'
            '  "pending_questions": ["string"],\n'
            '  "last_updated_turn": int\n'
            "}\n\n"
            f"Existing Ledger: {existing_repr}\n\n"
            f"History:\n{json.dumps(list(history), indent=2)}\n\n"
            "Respond ONLY with raw JSON."
        )

        try:
            raw_response = await self.completion_callable(prompt)
            # Clean possible markdown fence
            cleaned = raw_response.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

            parsed = json.loads(cleaned)
            ledger = StateLedger.model_validate(parsed)
            rejected_terms = _extract_rejected_terms(ledger.hard_constraints, history)
            ledger.active_state = _sanitize_active_state(ledger.active_state, rejected_terms)
            return ledger
        except (
            OSError,
            TimeoutError,
            ValueError,
            TypeError,
            RuntimeError,
            LookupError,
            ValidationError,
        ) as exc:
            # Graceful fallback to heuristic extraction when user-supplied LLM fails
            logger.warning("LLM ledger extraction failed; falling back to heuristics: %s", exc)
            return await self.fallback_extractor.extract_ledger(history, existing_ledger)
