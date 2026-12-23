"""From request to dashboard: gateway -> Redis stream -> worker -> Postgres -> metrics API."""
import asyncio
import json
import os

import asyncpg
import pytest
from redis.asyncio import Redis

from tests.conftest import auth
from tomato.gateway.tracing import STREAM
from tomato.workers.traces import GROUP, TraceWorker

DB = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@localhost:5432/tomato_test")
REDIS = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")
ADMIN = {"Authorization": "Bearer change-me"}


@pytest.fixture(autouse=True)
def empty_queue(client):
    del client.headers["X-Tomato-Cache"]
    client.portal.call(client.app.state.tracer.redis.delete, STREAM)


def with_worker(use, **kw):
    async def run():
        pool, redis = await asyncpg.create_pool(DB, min_size=1, max_size=2), Redis.from_url(REDIS)
        try:
            worker = TraceWorker(redis, pool, **kw)
            await worker.create_group()
            return await use(worker)
        finally:
            await redis.aclose()
            await pool.close()
    return asyncio.run(run())


def store_all():
    async def use(worker):
        while await worker.step(block_ms=10):
            pass
        return await worker.redis.xlen(STREAM)
    return with_worker(use)


def ask(client, key, content="Explain UPI", headers=None, **extra):
    r = client.post("/v1/chat/completions", headers=auth(key, **(headers or {})),
                    json={"model": "auto", "messages": [{"role": "user", "content": content}], **extra})
    client.portal.call(client.app.state.ledger.drain)
    return r


def get_trace(client, r, headers=ADMIN):
    assert store_all() == 0
    return client.get(f"/api/traces/{r.headers['x-request-id']}", headers=headers).json()


def test_every_required_field_is_traced(client, api_key):
    r = ask(client, api_key, "Mail a@b.com about UPI", headers={"X-Tomato-Chaos": "fail-provider=groq"})
    t = get_trace(client, r)
    assert t["outcome"] == "ok" and t["provider"] == "gemini" and t["fallback"] is True
    assert (t["prompt_tokens"], t["completion_tokens"]) == (10, 5)
    assert t["cost_inr"] == pytest.approx(float(r.headers["x-tomato-cost-inr"]))
    assert t["latency_ms"] >= t["overhead_ms"] >= 0
    assert t["cache"] == "bypass:chaos"
    assert [a["outcome"] for a in t["detail"]["attempts"]] == ["chaos", "chaos", "chaos", "ok"]
    assert t["detail"]["input"] == "Mail [EMAIL_1] about UPI" and t["detail"]["redacted"] == {"email": 1}


def test_cache_hits_show_what_they_saved(client, api_key):
    first = ask(client, api_key)
    t = get_trace(client, ask(client, api_key))
    assert t["cache"] == "hit_exact" and t["cost_inr"] == 0
    assert t["saved_inr"] == pytest.approx(float(first.headers["x-tomato-cost-inr"]))


def test_streams_are_traced_when_they_end(client, api_key):
    t = get_trace(client, ask(client, api_key, stream=True))
    assert t["stream"] and t["detail"]["output"] == "hello from groq" and t["prompt_tokens"] == 10


@pytest.mark.parametrize("limits,content,outcome,code", [
    ({"rpm": 0}, "hi", "limited", "rate_limit_exceeded"),
    ({"blocked_topics": ["crypto"]}, "crypto?", "blocked", "blocked_topic")])
def test_refused_requests_are_traced(client, limits, content, outcome, code):
    key = client.post("/api/eval/team", json=limits).json()["api_key"]
    t = get_trace(client, ask(client, key, content))
    assert (t["outcome"], t["error_code"]) == (outcome, code)


def test_failed_requests_are_traced_with_their_attempts(client, api_key):
    r = client.post("/v1/chat/completions", headers=auth(api_key, **{"X-Tomato-Chaos": "fail-provider=groq,gemini"}),
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    client.portal.call(client.app.state.ledger.drain)
    store_all()
    t = client.get("/api/traces?outcome=error&limit=1", headers=ADMIN).json()["traces"][0]
    assert t["error_code"] == "all_providers_failed" and t["provider"] is None


def test_crashed_worker_loses_nothing_and_duplicates_nothing(client, api_key):
    r = ask(client, api_key)

    async def crash_after_reading(worker):
        await worker.redis.xreadgroup(GROUP, "crashed", {STREAM: ">"})
        return (await worker.redis.xpending(STREAM, GROUP))["pending"]
    assert with_worker(crash_after_reading) == 1

    async def recover(worker):
        return [await worker.step(block_ms=10), await worker.step(block_ms=10)]
    assert with_worker(recover, claim_after_s=0) == [1, 0]
    assert client.get(f"/api/traces/{r.headers['x-request-id']}", headers=ADMIN).status_code == 200


def test_unreadable_event_does_not_block_the_queue(client, api_key):
    client.portal.call(client.app.state.tracer.redis.xadd, STREAM, {"event": "not json"})
    assert get_trace(client, ask(client, api_key))["outcome"] == "ok"


def test_requests_succeed_while_the_queue_is_down(client, api_key):
    tracer = client.app.state.tracer
    tracer.redis = Redis.from_url("redis://localhost:1", socket_connect_timeout=0.2)
    assert ask(client, api_key).status_code == 200
    assert tracer.dropped == 1


def test_metrics(client):
    key = client.post("/api/eval/team", json={}).json()
    for content in ("one question", "one question", "another question"):
        ask(client, key["api_key"], content)
    store_all()
    m = client.get("/api/metrics?hours=1", headers=ADMIN).json()
    mine = next(t for t in m["teams"] if t["team_id"] == key["team_id"])
    assert (mine["requests"], mine["ok"], mine["cache_hits"], mine["cache_misses"]) == (3, 3, 1, 2)
    assert mine["cache_hit_rate"] == pytest.approx(1 / 3) and mine["spend_inr"] > 0 and mine["saved_inr"] > 0
    assert m["total"]["p95"] >= m["total"]["p50"] > 0
    assert sum(b["requests"] for b in m["series"]) == m["total"]["requests"] and len(m["series"]) == 30


def test_access(client, api_key):
    r = ask(client, api_key)
    store_all()
    url = f"/api/traces/{r.headers['x-request-id']}"
    assert client.get("/api/metrics").status_code == 401
    assert client.get(url, headers={"Authorization": "Bearer wrong"}).status_code == 401
    client.app.state.settings.public_dashboard = True
    shown = client.get(url).json()
    assert shown["previews_hidden"] and "input" not in shown["detail"] and "output" not in shown["detail"]
    assert "input" in client.get(url, headers=ADMIN).json()["detail"]
