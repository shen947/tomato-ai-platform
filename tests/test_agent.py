import json

import httpx
import pytest

from tomato.agent.tools import RefundTools
from tomato.controlplane.prompts import find_variables


@pytest.fixture
def agent(client):
    async def through_the_app():
        client.app.state.agent.gateway = httpx.AsyncClient(transport=httpx.ASGITransport(client.app), base_url="http://gateway")
    client.portal.call(through_the_app)
    return client


def call(name, **arguments):
    return {"content": None, "tool_calls": [{"id": "c1", "type": "function",
                                             "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def chat(client, message, **extra):
    return client.post("/api/agent/chat", json={"message": message, **extra})


def test_refund_from_question_to_money(agent, upstream):
    upstream.messages = [call("get_order", order_id="48213"),
                         call("issue_refund", order_id="48213", amount_inr=120, reason="missing_item"),
                         {"content": "Done: ₹120 are on their way."}]
    r = chat(agent, "My garlic naan is missing from order 48213").json()
    assert r["answer"] == "Done: ₹120 are on their way."
    tools = [s for s in r["steps"] if s["type"] == "tool"]
    assert tools[0]["result"]["total_inr"] == 520 and tools[1]["result"]["refunded_inr"] == 120
    models = [s for s in r["steps"] if s["type"] == "model"]
    assert len(models) == 3 and models[0]["prompt"] == "refund-agent@1" and models[0]["model"] == "openai/gpt-oss-120b"
    # The model saw the instructions, the customer's words and the tool results
    seen = upstream.calls[-1][1]["messages"]
    assert [m["role"] for m in seen] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert "Priya" in seen[0]["content"] and not find_variables(seen[:1])


def test_calls_are_traced_together(agent, upstream):
    from tests.test_traces import ADMIN, store_all
    upstream.messages = [call("list_orders"), {"content": "Which one?"}]
    r = chat(agent, "I want a refund").json()
    agent.portal.call(agent.app.state.ledger.drain)
    store_all()
    traces = agent.get(f"/api/traces?session={r['session_id']}", headers=ADMIN).json()["traces"]
    assert len(traces) == 2 and {t["team"] for t in traces} == {"refund-agent"} and traces[0]["prompt"] == "refund-agent@1"


def test_conversation_continues_and_remembers_the_refund(agent, upstream):
    refund = call("issue_refund", order_id="48213", amount_inr=120, reason="missing_item")
    upstream.messages = [refund, {"content": "Refunded."}, refund, {"content": "Already refunded."}]
    first = chat(agent, "naan missing").json()
    second = chat(agent, "again please", session_id=first["session_id"]).json()
    assert "already refunded" in second["steps"][1]["result"]["error"]
    assert upstream.calls[-2][1]["messages"][1]["content"] == "naan missing"


def test_outage_of_a_provider_does_not_stop_the_agent(agent, upstream):
    upstream.messages = [call("get_order", order_id="48213"), {"content": "Hello"}]
    r = chat(agent, "order 48213", chaos="groq").json()
    assert all(s["provider"] == "gemini" and s["fallback"] for s in r["steps"] if s["type"] == "model")


def test_everything_down_is_a_friendly_error(agent, upstream):
    upstream.script["groq"], upstream.script["gemini"] = [500] * 50, [500] * 50
    r = chat(agent, "hi")
    assert r.status_code == 503 and "try again" in r.json()["detail"]


def test_streamed_steps(agent, upstream):
    upstream.messages = [call("list_orders"), {"content": "Which one?"}]
    text = chat(agent, "refund", stream=True).text
    assert [json.loads(l[6:])["type"] for l in text.splitlines() if l.startswith("data: ")] == [
        "session", "model", "tool", "model", "answer"]


def test_endless_tool_loop_is_stopped(agent, upstream):
    upstream.messages = [call("list_orders")] * 20
    assert chat(agent, "hi").status_code == 503 and len(upstream.calls) == 8


def test_revoked_key_is_replaced(agent, upstream):
    agent.app.state.agent._key = "tmt_old"
    upstream.messages = [{"content": "Hello"}]
    assert chat(agent, "hi").status_code == 200


@pytest.mark.parametrize("order,amount,reason,allowed", [
    ("48213", 120, "missing_item", True), ("#48213", 520, "never_arrived", True), ("48190", 600, "very_late", True),
    ("48213", 521, "missing_item", "only ₹520"), ("48213", 0, "missing_item", "above 0"), ("48213", -5, "missing_item", "above 0"),
    ("48213", 100, "taste", "one of"), ("48213", 520, "very_late", "5 minutes late"), ("47955", 320, "missing_item", "48 hours"),
    ("48201", 300, "missing_item", "human"), ("48102", 240, "missing_item", "already refunded"),
    ("48230", 200, "never_arrived", "still on its way"), ("48222", 240, "missing_item", "no order"), ("1 OR 1=1", 1, "missing_item", "no order")])
def test_the_tool_enforces_the_policy_itself(client, order, amount, reason, allowed):
    async def run():
        session = await client.app.state.agent.open_session()
        return await RefundTools(client.app.state.agent.pool, session, "Priya").call(
            "issue_refund", json.dumps({"order_id": order, "amount_inr": amount, "reason": reason}))
    result = client.portal.call(run)
    assert result.get("refunded_inr") == amount if allowed is True else allowed in result["error"]


@pytest.mark.parametrize("name,arguments", [("drop_table", "{}"), ("get_order", "not json"), ("get_order", "[]"),
                                            ("get_order", '{"id": 1}'), ("issue_refund", '{"order_id": "48213"}')])
def test_bad_tool_calls_become_errors_the_model_can_read(client, name, arguments):
    async def run():
        session = await client.app.state.agent.open_session()
        return await RefundTools(client.app.state.agent.pool, session, "Priya").call(name, arguments)
    assert "error" in client.portal.call(run)
