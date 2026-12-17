# Context Guard — Architecture & Feature Map

> Note: Documentation alone is never treated as sufficient. Every architectural boundary, banned API, and invariant listed here is **deterministically enforced** in `pyproject.toml`, `scripts/verify.py`, and `tests/`.

## 1. Layer DAG (Enforced by `import-linter` & `scripts/verify.py`)

```
┌───────────────────────────────────────────────────────────┐
│  Adapters:  context_guard.proxy   |   context_guard.mcp   │
│  (FastAPI HTTP Reverse Proxy)     |   (MCP Tool Server)   │
└──────────────────────────┬────────┴──────────┬────────────┘
                           │                   │
                           ▼                   ▼
┌───────────────────────────────────────────────────────────┐
│  Engines: context_guard.evaluators | context_guard.compressors │
│  (Layer 1 Deterministic Scorer)    | (Layer 2 State Ledger)    │
└──────────────────────────┬─────────┴─────────┬────────────┘
                           │                   │
                           ▼                   ▼
┌───────────────────────────────────────────────────────────┐
│  Domain Core:          context_guard.core                 │
│  (Pydantic Models, Token Estimation, Message Sanitization)│
└───────────────────────────────────────────────────────────┘
```

### Hard Boundary Rules
1. `context_guard.core` has **zero** dependencies on engines, adapters, or web/transport frameworks.
2. `context_guard.evaluators` and `context_guard.compressors` are independent sibling engines and must never import each other or `fastapi`/`starlette`/`httpx`/`uvicorn`/`mcp`.
3. `context_guard.proxy` and `context_guard.mcp` are independent sibling adapters and must never import each other.

## 2. Feature Map

| Feature | Module | Entrypoint / Surface | Contract / Verification |
| :--- | :--- | :--- | :--- |
| Domain Models & Pure Helpers | `context_guard.core.models` | `HealthReport`, `StateLedger`, `estimate_tokens_fast`, `sanitize_messages` | `tests/test_evaluators.py`, `tests/test_invariants_fuzz.py` |
| Layer 1 Deterministic Evaluator | `context_guard.evaluators.deterministic` | `DeterministicEvaluator.evaluate()` | `tests/test_evaluators.py`, `tests/test_invariants_fuzz.py`, `tests/test_benchmarks.py` |
| Layer 2 State-Ledger Compressor | `context_guard.compressors.engine` | `ContextCompressor.compress()`, `format_for_inference()` | `tests/test_compressors.py`, `tests/test_invariants_fuzz.py` |
| Ledger Extractors | `context_guard.compressors.extractor` | `HeuristicLedgerExtractor`, `LLMLedgerExtractor` | `tests/test_compressors.py` |
| OpenAI Reverse Proxy & Dashboard | `context_guard.proxy.server` | `/health`, `/v1/models`, `/v1/chat/completions`, `/api/inspect`, `/api/metrics`, `/` | `tests/test_proxy.py`, `tests/test_contracts.py` |
| MCP Server Tools & Prompts | `context_guard.mcp.server` | `inspect_context_health`, `compress_context_buffer`, `generate_state_ledger`, `context_audit` | `tests/test_mcp.py`, `tests/test_contracts.py` |
| Formal State Machine Spec | `specs/ContextGuardStateMachine.tla` | `TypeInvariant`, `SafetyInvariants` | Verified via `tests/test_invariants_fuzz.py` |

## 3. Banned Error-Prone APIs & Anti-Patterns

- `eval`, `exec`, `pickle`, `marshal`: banned via Ruff `TID251` in `pyproject.toml`.
- Blind `except Exception: pass` (`BLE001` / `S110`): banned via Ruff; errors must be narrowed or logged with context.
- Unmanaged `httpx.AsyncClient(...)`: banned outside lifespan or `async with` by `scripts/verify.py` AST guardrail.
