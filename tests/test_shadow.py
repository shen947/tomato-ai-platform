
import pytest

from tests.conftest import auth
from tomato.gateway.api import merge_tool_calls
from tomato.gateway.shadow import MAX_AT_ONCE

H = {"X-Requested-With": "tomato"}
CANDIDATE = "gemini/gemini-3.1-flash-lite"


@pytest.fixture
def team(client):
    client.post("/admin/api/login", json={"token": "change-me"})
    r = client.post("/admin/api/teams", json={"name": "Shadowed", "shadow_model": CANDIDATE}, headers=H).json()
    return r


def ask(client, team, content="Explain UPI", headers=None, **extra):
    r = client.post("/v1/chat/completions", headers=auth(team["api_key"], **(headers or {})),
                    json={"model": "auto", "messages": [{"role": "user", "content": content}], **extra})
    client.portal.call(client.app.state.ledger.drain)
    return r


def result(client, team):
    data = client.get("/admin/api/shadow").json()
    return (next((r for r in data["report"] if r["team_id"] == team["id"]), None),
            [s for s in data["samples"] if s["team_id"] == team["id"]])


@pytest.mark.parametrize("stream", [False, True])
def test_candidate_is_compared_in_the_background(client, team, upstream, stream):
    r = ask(client, team, stream=stream)
    assert "hello from groq" in r.text or "from groq" in r.text  # the caller only sees the model in use
    assert [p for p, _ in upstream.calls] == ["groq", "gemini"]
    report, samples = result(client, team)
    assert (report["requests"], report["failed"]) == (1, 0) and report["candidate_cost"] > report["primary_cost"] > 0
    assert 0.5 < report["similarity"] < 1 and samples[0]["candidate_text"] == "hello from gemini"
    assert client.get("/v1/usage", headers=auth(team["api_key"])).json()["tokens_used"] == 15  # not charged


def test_tool_calls_are_compared(client, team, upstream):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    ask(client, team, tools=tools)
    assert result(client, team)[0]["same_tools"] == 1
    upstream.messages = [{"content": None, "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"a":1}'}}]},
                         {"content": None, "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"a":2}'}}]}]
    ask(client, team, tools=tools)
    assert result(client, team)[0]["same_tools"] == 0.5


def test_failing_candidate_harms_nobody(client, team, upstream):
    upstream.script["gemini"] = [500] * 10
    for i in range(6):
        assert ask(client, team, f"question {i}").status_code == 200
    report, _ = result(client, team)
    assert report["failed"] == 6 and report["similarity"] is None
    assert client.get("/health").json()["providers"]["gemini"]["state"] == "closed"


def test_not_for_outage_tests_evals_or_the_model_itself(client, team, upstream):
    ask(client, team, headers={"X-Tomato-Chaos": "fail-provider=gemini"})
    ask(client, team, model="openai/gpt-oss-20b", headers={"X-Tomato-Fallback": "off"})
    ask(client, team, model=CANDIDATE)
    assert len(upstream.calls) == 3 and result(client, team)[0] is None


def test_share_and_limit_at_once(client, team, upstream):
    shadow = client.app.state.shadow
    client.patch(f"/admin/api/teams/{team['id']}", json={"shadow_percent": 30}, headers=H)
    shadow.dice = lambda: 0.31
    ask(client, team)
    shadow.dice, shadow.running = (lambda: 0.29), MAX_AT_ONCE
    ask(client, team)
    assert len(upstream.calls) == 2 and shadow.skipped == 1
    shadow.running = 0
    ask(client, team)
    assert len(upstream.calls) == 4


def test_previews_are_redacted_and_private(client, team, upstream):
    upstream.replies = ["Call 9876543210", "Call 9876543210"]
    ask(client, team)
    assert result(client, team)[1][0]["primary_text"] == "Call [PHONE_1]"
    client.cookies.clear()
    client.app.state.settings.public_dashboard = True
    assert result(client, team)[1][0]["primary_text"] is None


def test_unknown_candidate_is_refused(client, team):
    assert client.patch(f"/admin/api/teams/{team['id']}", json={"shadow_model": "gpt-9"}, headers=H).status_code == 400


def test_streamed_tool_calls_are_put_together():
    deltas = [{"index": 0, "function": {"name": "f", "arguments": ""}}, {"index": 0, "function": {"arguments": '{"a"'}},
              {"index": 1, "function": {"name": "g", "arguments": "{}"}}, {"index": 0, "function": {"arguments": ":1}"}}]
    assert [c["function"] for c in merge_tool_calls(deltas)] == [
        {"name": "f", "arguments": '{"a":1}'}, {"name": "g", "arguments": "{}"}]
