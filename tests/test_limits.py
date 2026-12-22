"""Budgets and rate limits against a real Redis and Postgres."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
import redis as sync_redis

from tests.conftest import auth
from tomato.gateway.usage import Ledger, parse_usage

BODY = {"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}]}
COST = (10 * 0.075 + 5 * 0.30) * 92.5 / 1_000_000  # the fake provider reports 10 + 5 tokens


def team(client, **limits):
    return client.post("/api/eval/team", json=limits).json()["api_key"]


def ask(client, key, **extra):
    return client.post("/v1/chat/completions", json={**BODY, **extra}, headers=auth(key))


def usage(client, key):
    return client.get("/v1/usage", headers=auth(key)).json()


def test_rpm_limit(client):
    key = team(client, rpm=2)
    assert [ask(client, key).status_code for _ in range(3)] == [200, 200, 429]
    r = ask(client, key)
    assert r.json()["error"]["code"] == "rate_limit_exceeded"
    assert 1 <= int(r.headers["retry-after"]) <= 61
    assert ask(client, team(client, rpm=2)).status_code == 200  # other teams are unaffected


def test_usage_matches_provider_counts(client):
    key = team(client)
    r = ask(client, key)
    assert float(r.headers["x-tomato-cost-inr"]) == pytest.approx(COST, rel=1e-4)
    ask(client, key)
    u = usage(client, key)
    assert u["tokens_used"] == 30 and u["inr_used"] == pytest.approx(2 * COST, rel=1e-4)


def test_streaming_is_metered_and_usage_chunk_is_opt_in(client):
    key = team(client)
    plain = ask(client, key, stream=True).text
    asked = ask(client, key, stream=True, stream_options={"include_usage": True}).text
    assert '"usage"' not in plain and '"usage"' in asked
    assert usage(client, key)["tokens_used"] == 30


def test_inr_budget_blocks_with_clear_error(client):
    key = team(client, budget_inr=COST * 1.5)
    assert [ask(client, key).status_code for _ in range(3)] == [200, 200, 429]
    err = ask(client, key).json()["error"]
    assert err["code"] == "budget_exceeded" and "₹" in err["message"]


def test_zero_budget_blocks_everything(client):
    assert ask(client, team(client, budget_inr=0)).status_code == 429


def test_parallel_burst_cannot_overshoot_the_budget(client, upstream):
    # Room for about one request: the reservation of the first must stop the others.
    key = team(client, budget_inr=COST * 1.5)
    with ThreadPoolExecutor(20) as pool:
        codes = list(pool.map(lambda _: ask(client, key).status_code, range(20)))
    assert set(codes) == {200, 429}
    assert usage(client, key)["inr_used"] <= COST * 2.01


def test_failed_requests_cost_nothing_and_release_their_reservation(client):
    key = team(client, budget_inr=COST * 1.5)
    r = client.post("/v1/chat/completions", json=BODY,
                    headers=auth(key, **{"X-Tomato-Chaos": "fail-provider=groq,gemini"}))
    assert r.status_code == 503
    assert ask(client, key).status_code == 200
    assert usage(client, key)["tokens_used"] == 15


def test_spend_survives_a_redis_wipe(client):
    key = team(client, budget_inr=COST * 1.5)
    ask(client, key), ask(client, key)
    client.portal.call(client.app.state.ledger.drain)
    sync_redis.Redis(port=6379, db=15).flushdb()
    assert ask(client, key).status_code == 429
    assert usage(client, key)["tokens_used"] == 30


def test_limits_still_work_while_redis_is_down(client):
    key = team(client, rpm=2, budget_inr=100)
    client.app.state.limiter.redis.connection_pool.connection_kwargs["port"] = 1
    client.portal.call(client.app.state.limiter.redis.connection_pool.disconnect)
    assert [ask(client, key).status_code for _ in range(3)] == [200, 200, 429]


def test_thinking_tokens_are_billed():
    # Gemini style: 40 thinking tokens appear only in the total
    u = parse_usage({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 55})
    assert (u.prompt_tokens, u.completion_tokens, u.total_tokens) == (10, 45, 55)


def test_drain_returns_when_the_last_task_has_only_just_finished():
    async def run():
        ledger = Ledger(pool=None)
        task = ledger.spawn(asyncio.sleep(0))
        while not task.done():
            await asyncio.sleep(0)
        ledger._tasks.add(task)  # finished, but its done-callback has not removed it yet
        await ledger.drain()
        return len(ledger._tasks)
    assert asyncio.run(run()) == 0
