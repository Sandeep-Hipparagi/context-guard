"""Contract tests verifying HTTP OpenAPI, telemetry headers, metrics, and MCP schemas."""

import httpx
import pytest
from fastapi.testclient import TestClient

from context_guard.mcp.server import mcp_server
from context_guard.proxy.config import ProxyConfig
from context_guard.proxy.server import create_app


def test_openapi_route_contracts() -> None:
    """Verify FastAPI OpenAPI schema exposes all documented endpoints and methods."""
    app = create_app()
    schema = app.openapi()
    paths = schema.get("paths", {})

    expected_routes = {
        "/health": {"get"},
        "/api/metrics": {"get"},
        "/api/inspect": {"post"},
        "/v1/models": {"get"},
        "/models": {"get"},
        "/v1/chat/completions": {"post"},
        "/": {"get"},
        "/dashboard": {"get"},
    }

    for route, methods in expected_routes.items():
        assert route in paths, f"Missing route in OpenAPI contract: {route}"
        for method in methods:
            assert method in paths[route], f"Missing {method.upper()} on {route}"


@pytest.mark.asyncio
async def test_telemetry_and_metrics_contracts() -> None:
    """Verify /api/metrics accurately tracks inspected requests, statuses, and errors."""

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if "unreachable" in str(request.url):
            raise httpx.ConnectError("Connection refused", request=request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
            headers={"content-type": "application/json"},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    app = create_app(
        config=ProxyConfig(UPSTREAM_BASE_URL="http://mock-upstream/v1"),
        client=mock_client,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 1. Inspect healthy short payload -> negative compression guard skips inflation
        res_inspect = await client.post(
            "/api/inspect",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
        assert res_inspect.status_code == 200
        assert "X-Context-Health-Status" in res_inspect.headers
        assert "X-Context-Penalty-Score" in res_inspect.headers
        assert "X-Context-Tokens-Saved" in res_inspect.headers
        inspect_data = res_inspect.json()
        assert inspect_data["metrics"]["compression_applied"] is False
        assert inspect_data["metrics"]["skip_reason"] == "skipped_no_savings"
        assert inspect_data["metrics"]["active_failure_modes"] == 0
        assert inspect_data["metrics"]["total_detections"] == 0

        # 2. Inspect RED poisoning payload -> forces ledger reset, aligns counts, purges Flask
        red_messages = [
            {"role": "user", "content": "Scaffold a new microservice API for user authentication."},
            {
                "role": "assistant",
                "content": (
                    "Here is your new service built with Flask:\n\n"
                    "from flask import Flask\napp = Flask(__name__)"
                ),
            },
            {"role": "user", "content": "No, don't use Flask, use FastAPI"},
            {
                "role": "assistant",
                "content": (
                    "Here is the service using Flask:\n\n"
                    "from flask import Flask\napp = Flask(__name__)"
                ),
            },
            {"role": "user", "content": "Stop doing that, I explicitly instructed no Flask."},
            {
                "role": "assistant",
                "content": (
                    "Understood. Here is the Flask setup updated:\n\n"
                    "from flask import Flask\napp = Flask(__name__)"
                ),
            },
        ]
        res_inspect_red = await client.post("/api/inspect", json={"messages": red_messages})
        assert res_inspect_red.status_code == 200
        red_data = res_inspect_red.json()
        assert red_data["metrics"]["active_failure_modes"] == 1
        assert red_data["metrics"]["total_detections"] == 3
        assert red_data["metrics"]["reset_forced"] is True
        assert red_data["metrics"]["compression_applied"] is True
        active_state = red_data["state_ledger"]["active_state"]
        assert "Flask" not in active_state
        assert "app" not in active_state
        assert "flask" not in [t.lower() for t in active_state.get("technologies", [])]

        # 3. Proxy RED payload -> triggers intervention + compression
        res_red = await client.post(
            "/v1/chat/completions",
            json={"model": "llama-3.1-8b-instant", "messages": red_messages},
        )
        assert res_red.status_code == 200
        assert res_red.headers["X-Context-Health-Status"] == "🔴 Critical"

        # 4. Check telemetry metrics
        metrics_res = await client.get("/api/metrics")
        assert metrics_res.status_code == 200
        metrics = metrics_res.json()
        assert metrics["total_inspected"] == 3
        assert metrics["total_proxied"] == 1
        assert metrics["status_counts"]["green"] == 1
        assert metrics["status_counts"]["red"] == 2
        assert metrics["upstream_errors"] == 0


def test_malformed_request_body_contracts() -> None:
    """Verify proxy returns standardized 400 JSON errors on invalid payloads."""
    app = create_app()
    with TestClient(app) as client:
        res_bad_json = client.post(
            "/api/inspect",
            content=b"{not-valid-json",
            headers={"content-type": "application/json"},
        )
        assert res_bad_json.status_code == 400
        assert res_bad_json.json()["error"]["type"] == "invalid_request_error"

        res_non_list = client.post(
            "/v1/chat/completions",
            json={"messages": "not-a-list"},
        )
        assert res_non_list.status_code == 400
        assert res_non_list.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.asyncio
async def test_mcp_tool_schema_contracts() -> None:
    """Verify MCP tools publish explicit JSON parameter schemas."""
    tools = await mcp_server.list_tools()
    by_name = {t.name: t for t in tools}

    assert set(by_name) == {
        "inspect_context_health",
        "compress_context_buffer",
        "generate_state_ledger",
    }
    for name, tool in by_name.items():
        schema = tool.input_schema
        assert isinstance(schema, dict), f"Tool {name} missing input_schema"
        assert "messages" in schema.get("properties", {}), f"Tool {name} missing messages param"
