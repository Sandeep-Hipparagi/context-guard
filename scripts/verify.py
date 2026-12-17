#!/usr/bin/env python3
"""Deterministic Verification Driver for Context Guard.

Enforces Pre-Production, While-Building, and Post-Production gates:
  1. AST Architectural & Anti-Pattern Guardrails (actionable root-cause errors)
  2. Import-Linter Layer DAG Contracts
  3. Ruff Lint + Format Verification
  4. Strict Mypy Type Checking
  5. Pytest Suite (Unit, Integration, Contracts, Hypothesis Fuzzing, Benchmarks) + Coverage
  6. Emits JSON & Markdown verification artifacts under artifacts/
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"


@dataclass
class GuardrailViolation:
    """Actionable deterministic guardrail violation."""

    rule_id: str
    file: str
    line: int
    root_cause: str
    remediation: str


@dataclass
class StageResult:
    """Outcome of a single verification stage."""

    name: str
    passed: bool
    duration_sec: float
    command: str
    summary: str


def _is_inside_context_manager_or_lifespan(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Return True if an AsyncClient instantiation is scoped inside async with or lifespan()."""
    cur: ast.AST | None = node
    while cur is not None:
        if isinstance(cur, ast.AsyncWith | ast.With):
            return True
        if isinstance(cur, ast.AsyncFunctionDef | ast.FunctionDef) and cur.name == "lifespan":
            return True
        cur = parents.get(cur)
    return False


def check_ast_guardrails(source_root: Path) -> list[GuardrailViolation]:
    """Scan Python source files for error-prone APIs and architectural anti-patterns."""
    violations: list[GuardrailViolation] = []

    for py_file in sorted(source_root.rglob("*.py")):
        rel_path = py_file.relative_to(ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)

        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        for node in ast.walk(tree):
            # 1. Prevent leaked httpx.AsyncClient outside async with / lifespan
            if isinstance(node, ast.Call):
                func = node.func
                is_async_client = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "AsyncClient"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "httpx"
                )
                if is_async_client and not _is_inside_context_manager_or_lifespan(node, parents):
                    violations.append(
                        GuardrailViolation(
                            rule_id="CG001",
                            file=rel_path,
                            line=node.lineno,
                            root_cause=(
                                "Unmanaged httpx.AsyncClient() outside 'async with' or lifespan()."
                            ),
                            remediation=(
                                "Use 'async with httpx.AsyncClient(...) as client:' or "
                                "_resolve_http_client(request) to prevent socket leaks."
                            ),
                        )
                    )

            # 2. Prevent mutable default arguments in function signatures
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                all_defaults = list(node.args.defaults) + [
                    d for d in node.args.kw_defaults if d is not None
                ]
                for default in all_defaults:
                    if isinstance(default, ast.List | ast.Dict | ast.Set):
                        violations.append(
                            GuardrailViolation(
                                rule_id="CG002",
                                file=rel_path,
                                line=default.lineno,
                                root_cause=(
                                    f"Mutable default argument in '{node.name}()' "
                                    "leaks state across calls."
                                ),
                                remediation=(
                                    "Use 'None' as default and initialize inside the function body."
                                ),
                            )
                        )

            # 3. Prevent bare except or silent broad Exception: pass
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    violations.append(
                        GuardrailViolation(
                            rule_id="CG003",
                            file=rel_path,
                            line=node.lineno,
                            root_cause=(
                                "Bare 'except:' catches BaseException "
                                "(including KeyboardInterrupt)."
                            ),
                            remediation=(
                                "Catch explicit exception types and log or "
                                "handle deterministically."
                            ),
                        )
                    )
                elif (
                    isinstance(node.type, ast.Name)
                    and node.type.id == "Exception"
                    and len(node.body) == 1
                    and isinstance(node.body[0], ast.Pass)
                ):
                    violations.append(
                        GuardrailViolation(
                            rule_id="CG004",
                            file=rel_path,
                            line=node.lineno,
                            root_cause=(
                                "Silent 'except Exception: pass' hides failures "
                                "and breaks auditing."
                            ),
                            remediation=(
                                "Narrow the exception class and emit a structured "
                                "warning or error response."
                            ),
                        )
                    )

    return violations


def _run_cmd(name: str, cmd: list[str]) -> StageResult:
    """Execute a subprocess stage and capture structured summary."""
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.perf_counter() - start, 3)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    tail_lines = output.splitlines()[-15:] if output else []
    summary = "\n".join(tail_lines)
    if proc.returncode != 0:
        print(f"\n[FAIL] {name} ({elapsed:.2f}s)\n{output}\n")
    else:
        print(f"[PASS] {name} ({elapsed:.2f}s)")
    return StageResult(
        name=name,
        passed=proc.returncode == 0,
        duration_sec=elapsed,
        command=" ".join(cmd),
        summary=summary,
    )


def _write_artifacts(stages: list[StageResult], ast_violations: list[GuardrailViolation]) -> None:
    """Persist machine-readable JSON and human-reviewable Markdown verification artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cov_path = ARTIFACTS_DIR / "coverage.json"
    coverage_pct: float | None = None
    if cov_path.exists():
        try:
            cov_data = json.loads(cov_path.read_text(encoding="utf-8"))
            coverage_pct = round(float(cov_data["totals"]["percent_covered"]), 2)
        except (KeyError, ValueError, TypeError):
            coverage_pct = None

    overall_passed = all(s.passed for s in stages) and not ast_violations
    timestamp = datetime.now(tz=timezone.utc).isoformat()

    report_payload = {
        "timestamp_utc": timestamp,
        "overall_passed": overall_passed,
        "coverage_percent": coverage_pct,
        "ast_violations": [asdict(v) for v in ast_violations],
        "stages": [asdict(s) for s in stages],
    }
    (ARTIFACTS_DIR / "verification-report.json").write_text(
        json.dumps(report_payload, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Context Guard Verification Artifact",
        "",
        f"- **Timestamp (UTC)**: `{timestamp}`",
        f"- **Overall Gate**: `{'PASSED' if overall_passed else 'FAILED'}`",
        f"- **Line/Branch Coverage**: `{coverage_pct}%`"
        if coverage_pct is not None
        else "- **Line/Branch Coverage**: `N/A`",
        "",
        "## Verification Stages",
        "",
        "| Stage | Status | Duration (s) | Command |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for stage in stages:
        icon = "PASS" if stage.passed else "FAIL"
        lines.append(f"| {stage.name} | `{icon}` | {stage.duration_sec:.2f} | `{stage.command}` |")

    if ast_violations:
        lines.extend(["", "## AST Guardrail Violations", ""])
        for v in ast_violations:
            lines.append(
                f"- **{v.rule_id}** `{v.file}:{v.line}` — {v.root_cause} (Fix: {v.remediation})"
            )

    (ARTIFACTS_DIR / "verification-report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _resolve_tlc_jar() -> Path | None:
    """Locate tla2tools.jar via TLA2TOOLS_JAR env var or .cache/tla2tools.jar."""
    env_jar = os.getenv("TLA2TOOLS_JAR")
    if env_jar:
        candidate = Path(env_jar).expanduser()
        if candidate.is_file():
            return candidate
    cached_jar = ROOT / ".cache" / "tla2tools.jar"
    return cached_jar if cached_jar.is_file() else None


def main() -> int:
    """Run all deterministic verification gates and emit artifacts."""
    parser = argparse.ArgumentParser(description="Context Guard Verification Driver")
    parser.add_argument(
        "--skip-cov",
        action="store_true",
        help="Skip pytest coverage enforcement for rapid local inner-loop checks.",
    )
    parser.add_argument(
        "--with-tlc",
        action="store_true",
        help="Require TLA+ TLC model checking (fails if java or tla2tools.jar is missing).",
    )
    args = parser.parse_args()

    py = sys.executable

    # Stage 1: AST Anti-Pattern Guardrails
    ast_start = time.perf_counter()
    violations = check_ast_guardrails(ROOT / "context_guard")
    ast_elapsed = round(time.perf_counter() - ast_start, 3)
    if violations:
        for v in violations:
            print(
                f"[FAIL] {v.rule_id} {v.file}:{v.line}\n"
                f"  Root cause: {v.root_cause}\n"
                f"  Fix:        {v.remediation}"
            )
    else:
        print(f"[PASS] AST Anti-Pattern Guardrails ({ast_elapsed:.2f}s)")

    stages: list[StageResult] = [
        StageResult(
            name="AST Anti-Pattern Guardrails",
            passed=not violations,
            duration_sec=ast_elapsed,
            command="check_ast_guardrails(context_guard)",
            summary=f"{len(violations)} violation(s) found.",
        )
    ]

    # Stage 2: Architectural Layer Contracts
    stages.append(_run_cmd("Import-Linter Architecture DAG", [py, "-m", "importlinter.cli"]))

    # Stage 3: Ruff Lint & Format
    stages.append(_run_cmd("Ruff Lint", [py, "-m", "ruff", "check", "."]))
    stages.append(_run_cmd("Ruff Format", [py, "-m", "ruff", "format", "--check", "."]))

    # Stage 4: Strict Mypy Type Check
    stages.append(_run_cmd("Mypy Strict Type Check", [py, "-m", "mypy", "context_guard", "tests"]))

    # Stage 5: Optional / Auto-Detected TLA+ TLC Model Check
    java_exe = shutil.which("java")
    tlc_jar = _resolve_tlc_jar()
    if java_exe and tlc_jar:
        tlc_meta = ROOT / ".cache" / "tlc-meta"
        tlc_meta.mkdir(parents=True, exist_ok=True)
        stages.append(
            _run_cmd(
                "TLA+ Formal Model Check (TLC)",
                [
                    java_exe,
                    "-XX:+UseParallelGC",
                    "-cp",
                    str(tlc_jar),
                    "tlc2.TLC",
                    "-workers",
                    "auto",
                    "-metadir",
                    str(tlc_meta),
                    "-config",
                    str(ROOT / "specs" / "ContextGuardStateMachine.cfg"),
                    str(ROOT / "specs" / "ContextGuardStateMachine.tla"),
                ],
            )
        )
    elif args.with_tlc:
        msg = (
            "TLC requested (--with-tlc) but java and/or tla2tools.jar was not found. "
            "Set TLA2TOOLS_JAR or place tla2tools.jar in .cache/tla2tools.jar."
        )
        print(f"[FAIL] TLA+ Formal Model Check (TLC)\n{msg}")
        stages.append(
            StageResult(
                name="TLA+ Formal Model Check (TLC)",
                passed=False,
                duration_sec=0.0,
                command="java -cp tla2tools.jar tlc2.TLC",
                summary=msg,
            )
        )

    # Stage 6: Pytest + Property Fuzzing + Contracts + Benchmarks + Coverage
    pytest_cmd = [py, "-m", "pytest", "-v"]
    if not args.skip_cov:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        pytest_cmd.extend(
            [
                "--cov=context_guard",
                "--cov-report=term-missing",
                f"--cov-report=json:{ARTIFACTS_DIR / 'coverage.json'}",
            ]
        )
    stages.append(_run_cmd("Pytest Verification Suite", pytest_cmd))

    _write_artifacts(stages, violations)

    return 0 if (all(s.passed for s in stages) and not violations) else 1


if __name__ == "__main__":
    raise SystemExit(main())
