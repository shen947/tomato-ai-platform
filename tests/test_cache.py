import json
import time

import pytest

from tests.conftest import auth
from tomato.gateway.cache import conflict


@pytest.fixture(autouse=True)
def cache_on(client):
    del client.headers["X-Tomato-Cache"]


def new_team(client, **kw):
    return client.post("/api/eval/team", json=kw).json()["api_key"]


def ask(client, key, question, system=None, headers=None, **extra):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    r = client.post("/v1/chat/completions", headers=auth(key, **(headers or {})),
                    json={"model": "auto", "messages": messages, **extra})
    client.portal.call(client.app.state.ledger.drain)  # answers are stored in the background
    return r


def status(r):
    return r.headers["x-tomato-cache"]


def test_exact_and_semantic_hits_cost_nothing(client, api_key, upstream):
    upstream.synonyms = {"cancel": "stop", "purchase": "order"}
    first = ask(client, api_key, "How do I cancel an order")
    assert status(first) == "miss"
    exact = ask(client, api_key, "  how do I cancel an ORDER? ")
    assert status(exact) == "hit_exact" and exact.json()["choices"] == first.json()["choices"]
    similar = ask(client, api_key, "Order: how do I stop an")  # same meaning, other word order
    assert status(similar) == "hit_semantic" and similar.headers["x-tomato-cost-inr"] == "0"
    assert len(upstream.calls) == 1
    assert client.get("/v1/usage", headers=auth(api_key)).json()["tokens_used"] == 15


def test_streams_are_stored_and_replayed(client, api_key, upstream):
    ask(client, api_key, "Explain UPI", stream=True)
    r = ask(client, api_key, "Explain UPI", stream=True)
    lines = [l[6:] for l in r.text.splitlines() if l.startswith("data: ")]
    assert status(r) == "hit_exact" and lines[-1] == "[DONE]"
    assert json.loads(lines[0])["choices"][0]["delta"]["content"] == "hello from groq"
    assert ask(client, api_key, "Explain UPI").json()["usage"]["total_tokens"] == 15


def test_teams_are_isolated(client, upstream):
    a, b = new_team(client), new_team(client)
    ask(client, a, "What is our refund policy")
    assert status(ask(client, b, "What is our refund policy")) == "miss"


@pytest.mark.parametrize("change", [
    {"system": "You are a pirate."}, {"temperature": 0.9}, {"model": "gemini-3.8-flash"}, {"user": "customer-2"},
    {"response_format": {"type": "json_object"}}])
def test_different_context_never_shares_an_answer(client, api_key, upstream, change):
    upstream.replies = ['{"a": 1}'] * 3
    ask(client, api_key, "What is our refund policy")
    assert status(ask(client, api_key, "What is our refund policy", **change)) == "miss"


def test_follow_up_depends_on_the_conversation(client, api_key):
    def follow_up(first):
        r = client.post("/v1/chat/completions", headers=auth(api_key), json={"model": "auto", "messages": [
            {"role": "user", "content": first}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "and how much is it"}]})
        client.portal.call(client.app.state.ledger.drain)
        return status(r)
    assert follow_up("Tell me about pizza") == "miss"
    assert follow_up("Tell me about biryani") == "miss"
    assert follow_up("Tell me about pizza") == "hit_exact"


@pytest.mark.parametrize("question,reason", [
    ("Is 9876543210 registered", "pii"), ("What is the weather in Mumbai", "time_sensitive")])
def test_never_cached(client, api_key, question, reason):
    assert status(ask(client, api_key, question)) == f"bypass:{reason}"
    assert status(ask(client, api_key, question)) == f"bypass:{reason}"


def test_tools_chaos_and_header_bypass(client, api_key):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    assert status(ask(client, api_key, "Explain UPI", tools=tools)) == "bypass:tools"
    assert status(ask(client, api_key, "Explain UPI", headers={"X-Tomato-Chaos": "fail-provider=groq"})) == "bypass:chaos"
    assert status(ask(client, api_key, "Explain UPI", headers={"X-Tomato-Cache": "bypass"})) == "bypass:requested"


def test_similar_but_different_details_is_a_miss(client, api_key, upstream):
    key = new_team(client, cache_threshold=0.5)
    ask(client, key, "Can I get a refund for a pizza of 500 rupees")
    r = ask(client, key, "Can I get a refund for a pizza of 900 rupees")
    assert status(r) == "miss" and r.headers["x-tomato-cache-rejected"] == "numbers"
    assert float(r.headers["x-tomato-cache-similarity"]) > 0.85


def test_threshold_and_ttl_are_configurable(client):
    strict, loose = new_team(client, cache_threshold=1.0), new_team(client, cache_threshold=0.6)
    for key, expected in ((strict, "miss"), (loose, "hit_semantic")):
        ask(client, key, "How do I reset the password of my account")
        assert status(ask(client, key, "How do I reset the password")) == expected
    short = new_team(client, cache_ttl_s=1)
    ask(client, short, "Explain UPI")
    time.sleep(1.1)
    assert status(ask(client, short, "Explain UPI")) == "miss"


def test_incomplete_answers_are_not_stored(client, api_key, upstream):
    upstream.finish_reason = "length"
    ask(client, api_key, "Explain UPI")
    assert status(ask(client, api_key, "Explain UPI")) == "miss"


def test_embeddings_outage_only_disables_semantic_matching(client, api_key, upstream):
    upstream.embeddings_status = 503
    assert ask(client, api_key, "Explain UPI").status_code == 200
    assert status(ask(client, api_key, "Explain UPI")) == "hit_exact"
    for i in range(5):
        assert ask(client, api_key, f"Question number {i}").status_code == 200
    assert len(upstream.embedding_calls) == 3  # then the breaker stops asking


def test_team_can_empty_its_cache(client, api_key):
    ask(client, api_key, "Explain UPI")
    assert client.delete("/v1/cache", headers=auth(api_key)).json() == {"deleted": 1}
    assert status(ask(client, api_key, "Explain UPI")) == "miss"


def test_blocked_topics_win_over_the_cache(client, upstream):
    key = new_team(client, blocked_topics=["crypto"])
    assert ask(client, key, "Explain crypto").status_code == 400


def test_embeddings_endpoint(client, api_key, upstream):
    r = client.post("/v1/embeddings", json={"input": ["a", "call 9876543210"]}, headers=auth(api_key)).json()
    assert len(r["data"]) == 2 and len(r["data"][0]["embedding"]) == 768
    assert upstream.embedding_calls == [["a", "call [PHONE_1]"]]
    assert client.get("/v1/usage", headers=auth(api_key)).json()["tokens_used"] == 7


@pytest.mark.parametrize("a,b,why", [
    ("Refund for order 48213", "Refund for order 48214", "numbers"),
    ("Can I refund a delivered order?", "Can I not refund a delivered order?", "negation"),
    ("How do I enable alerts for my account", "How do I disable alerts for my own account", "opposites"),
    ("What is the capital of France?", "What is the capital city of Germany?", "names"),
    ("what is the capital of france", "what is the capital of germany", "swapped_word"),
    ("How do I cancel my order?", "How can I cancel an order?", None),
    ("How do I cancel my order?", "What are the steps to cancel an order that I placed?", None),
    ("Why isn't my order here?", "Why is my order not here?", None),
    ("Explain UPI to me", "Please explain what UPI is", None),
])
def test_conflict(a, b, why):
    assert conflict(a, b) == why and conflict(b, a) == why


def test_hook_teams_with_a_budget_have_no_cache(client):
    """A budget test that repeats one prompt must be able to use the budget up."""
    key = new_team(client, budget_inr=0.0003)
    codes = [ask(client, key, "Say hi").status_code for _ in range(3)]
    assert codes[0] == 200 and codes[-1] == 429


def test_judge_decides_between_the_two_thresholds(client, upstream):
    key = new_team(client, cache_threshold=0.6)
    ask(client, key, "How do I reset the password of my account")
    upstream.judge_says = '{"same": false}'
    r = ask(client, key, "How do I reset the password")
    assert status(r) == "miss" and r.headers["x-tomato-cache-rejected"] == "judge"
    upstream.judge_says = "no idea"  # unusable answer counts as no
    assert status(ask(client, key, "How do I reset password of my account please")) == "miss"
    upstream.judge_says = '{"same": true}'
    assert status(ask(client, key, "reset the password: how do I")) in ("hit_exact", "hit_semantic")
    assert client.get("/v1/usage", headers=auth(key)).json()["tokens_used"] == 45  # judge calls are not billed


def test_judge_is_not_asked_when_a_detail_already_differs(client, upstream):
    key = new_team(client, cache_threshold=0.5)
    ask(client, key, "Can I get a refund for a pizza of 500 rupees")
    ask(client, key, "Can I get a refund for a pizza of 900 rupees")
    assert upstream.judged == []
