from datetime import datetime, timedelta

import pytest

from tests.conftest import auth
from tomato.controlplane.mcp import TOOLS, period_bounds
from tomato.gateway.usage import IST


@pytest.fixture
def rpc(client):
    client.app.state.settings.public_dashboard = True

    def send(method, params=None, **extra):
        return client.post("/mcp", json={"jsonrpc": "2.0", "id": 7, "method": method, "params": params or {}, **extra})
    return send


def call(rpc, name, **arguments):
    return rpc("tools/call", {"name": name, "arguments": arguments}).json()["result"]


def test_which_team_spent_the_most_yesterday(client, rpc):
    pool, store = client.app.state.store.pool, client.app.state.store
    noon = datetime.now(IST).replace(hour=12, minute=0) - timedelta(days=1)

    mine = set()  # the test database keeps the rows of earlier runs

    async def spend():
        for name, cost, when, kind in [("Small", 1, noon, "chat"), ("Big", 5, noon, "chat"), ("Old", 50, noon - timedelta(days=1), "chat"),
                                       ("Platform", 90, noon, "shadow")]:
            team = await store.create_team(name=f"MCP {name}")
            mine.add(team.id)
            await pool.execute("""INSERT INTO usage_ledger (request_id, team_id, key_id, provider, model, prompt_tokens, completion_tokens, cost_inr, created_at, kind)
                                  VALUES ($1, $2, 'k', 'groq', 'm', 10, 5, $3, $4, $5)""", f"mcp-{team.id}", team.id, cost, when, kind)
    client.portal.call(spend)
    teams = [t for t in call(rpc, "spend_by_team", period="yesterday")["structuredContent"]["teams_highest_spend_first"]
             if t["team_id"] in mine]
    assert [(t["team"], t["spent_inr"], t["tokens"]) for t in teams] == [("MCP Big", 5, 15), ("MCP Small", 1, 15)]


def test_days_are_indian_days():
    now = datetime(2027, 1, 1, 0, 30, tzinfo=IST)
    assert [d.isoformat() for d in period_bounds("yesterday", now)] == ["2026-12-31T00:00:00+05:30", "2027-01-01T00:00:00+05:30"]
    assert period_bounds("last_7_days", now)[0].day == 26 and period_bounds("this_month", now)[0].day == 1


def test_every_tool_answers(client, api_key, rpc):
    client.post("/v1/chat/completions", headers=auth(api_key), json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert {t["name"] for t in rpc("tools/list").json()["result"]["tools"]} == set(TOOLS)
    for name in TOOLS:
        assert call(rpc, name)["isError"] is False, name


@pytest.mark.parametrize("name, arguments", [("spend_by_team", {"period": "1999"}), ("platform_health", {"hours": 9999}),
                                             ("platform_health", {"hours": True}), ("budgets", {"x": 1}), ("recent_failures", {"team_id": 5})])
def test_bad_arguments_are_explained_to_the_model(rpc, name, arguments):
    assert call(rpc, name, **arguments)["isError"] is True


def test_protocol(client, rpc):
    assert rpc("initialize", {"protocolVersion": "2025-06-18"}).json()["result"]["protocolVersion"] == "2025-06-18"
    assert rpc("nope").json()["error"]["code"] == -32601
    assert rpc("tools/call", {"name": "drop_table"}).json()["error"]["code"] == -32602
    assert client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}).status_code == 202
    assert client.post("/mcp", content="{").json()["error"]["code"] == -32700
    assert client.post("/mcp", json=[]).status_code == 400
    assert client.get("/mcp").status_code == 405


def test_needs_the_admin_token_when_the_dashboard_is_private(client, rpc):
    client.app.state.settings.public_dashboard = False
    assert rpc("ping").status_code == 401
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Authorization": "Bearer change-me"})
    assert r.json()["result"] == {}
