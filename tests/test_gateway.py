import json

from tests.conftest import auth

MSG = [{"role": "user", "content": "hi"}]


def test_requires_key(client):
    assert client.post("/v1/chat/completions", json={"model": "auto", "messages": MSG}).status_code == 401
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": MSG}, headers=auth("bad"))
    assert r.status_code == 401


def test_eval_hooks(client):
    assert client.get("/api/eval/providers").json() == {"providers": ["gemini", "groq"]}
    assert client.post("/api/eval/team", json={"rpm": 5, "budget_inr": 10, "blocked_topics": ["crypto"]}) \
        .json()["api_key"].startswith("tmt_")


def test_auto_routes_by_policy_cheapest(client, api_key, upstream):
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": MSG}, headers=auth(api_key))
    assert r.status_code == 200
    assert r.headers["x-tomato-model"] == "openai/gpt-oss-20b"  # cheapest in catalog
    assert upstream.calls[0][1]["model"] == "openai/gpt-oss-20b"


def test_explicit_model_is_respected(client, api_key):
    r = client.post("/v1/chat/completions", json={"model": "gemini-3.8-flash", "messages": MSG}, headers=auth(api_key))
    assert r.headers["x-tomato-provider"] == "gemini"
    assert r.json()["choices"][0]["message"]["content"] == "hello from gemini"


def test_chaos_header_forces_fallback_to_other_provider(client, api_key, upstream):
    r = client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG},
                    headers=auth(api_key, **{"X-Tomato-Chaos": "fail-provider=groq"}))
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "gemini"
    assert r.headers["x-tomato-fallback"] == "true"
    assert all(p == "gemini" for p, _ in upstream.calls)  # groq never actually called


def test_chaos_does_not_trip_real_breaker(client, api_key):
    for _ in range(5):
        client.post("/v1/chat/completions", json={"model": "auto", "messages": MSG},
                    headers=auth(api_key, **{"X-Tomato-Chaos": "fail-provider=groq"}))
    assert client.get("/health").json()["providers"]["groq"]["state"] == "closed"


def test_retry_then_success_on_same_provider(client, api_key, upstream):
    upstream.script["groq"] = [500]  # first attempt fails, retry succeeds
    r = client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    assert r.headers["x-tomato-provider"] == "groq"
    assert r.headers["x-tomato-attempts"] == "2"
    assert r.headers["x-tomato-fallback"] == "false"  # a retry is not a fallback


def test_429_and_5xx_fall_back(client, api_key, upstream):
    upstream.script["groq"] = [429, 503]  # both attempts on groq fail
    r = client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "gemini"


def test_circuit_breaker_opens_and_skips_provider(client, api_key, upstream):
    upstream.script["groq"] = [500] * 3  # threshold=3 in test settings
    client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    assert client.get("/health").json()["providers"]["groq"]["state"] == "open"
    calls_before = len(upstream.calls)
    r = client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    assert r.headers["x-tomato-provider"] == "gemini"
    assert [p for p, _ in upstream.calls[calls_before:]] == ["gemini"]  # groq skipped, no network call


def test_all_providers_down_returns_503(client, api_key, upstream):
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": MSG},
                    headers=auth(api_key, **{"X-Tomato-Chaos": "fail-provider=groq,gemini"}))
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "all_providers_failed"


def test_400_gets_one_chance_on_the_other_provider(client, api_key, upstream):
    upstream.script["groq"] = [400]  # e.g. the model produced an invalid tool call
    r = client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "gemini"


def test_400_from_everyone_is_the_callers_fault(client, api_key, upstream):
    upstream.script["groq"], upstream.script["gemini"] = [400], [400]
    r = client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    assert r.status_code == 400
    assert len(upstream.calls) == 2  # one per provider, never retried


def test_429_cools_down_the_model_but_not_the_provider(client, api_key, upstream):
    upstream.script["groq"] = [429, 429]
    call = lambda model: client.post("/v1/chat/completions", json={"model": model, "messages": MSG}, headers=auth(api_key))
    assert call("openai/gpt-oss-20b").headers["x-tomato-provider"] == "gemini"
    assert client.get("/health").json()["providers"]["groq"]["state"] == "closed"
    before = len(upstream.calls)
    assert call("openai/gpt-oss-20b").headers["x-tomato-provider"] == "gemini"  # still out of quota
    assert [p for p, _ in upstream.calls[before:]] == ["gemini"]
    assert call("openai/gpt-oss-120b").headers["x-tomato-provider"] == "groq"  # has its own quota


def test_streaming_sse(client, api_key):
    with client.stream("POST", "/v1/chat/completions", headers=auth(api_key),
                       json={"model": "auto", "messages": MSG, "stream": True}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    text = "".join(json.loads(l[5:])["choices"][0]["delta"].get("content", "")
                   for l in lines[:-1] if json.loads(l[5:])["choices"])
    assert text == "hello from groq"


def test_streaming_falls_back_before_first_byte(client, api_key, upstream):
    upstream.script["groq"] = [503, 503]
    with client.stream("POST", "/v1/chat/completions", headers=auth(api_key),
                       json={"model": "openai/gpt-oss-20b", "messages": MSG, "stream": True}) as r:
        assert r.headers["x-tomato-provider"] == "gemini"
        body = "".join(r.iter_text())
    assert "from gemini" in body


def test_tool_calls_pass_through(client, api_key, upstream):
    tools = [{"type": "function", "function": {"name": "get_order", "parameters": {"type": "object", "properties": {}}}}]
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": MSG, "tools": tools}, headers=auth(api_key))
    call = r.json()["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_order"
    assert upstream.calls[0][1]["tools"] == tools


def test_models_endpoint(client, api_key):
    ids = [m["id"] for m in client.get("/v1/models", headers=auth(api_key)).json()["data"]]
    assert "auto" in ids and "groq/openai/gpt-oss-120b" in ids


def test_keep_alive_goes_on_after_a_failed_ping(monkeypatch):
    import asyncio

    import httpx

    from tomato import keepalive
    pings = []

    def answer(request):
        pings.append(str(request.url))
        if len(pings) == 1:
            raise httpx.ConnectError("down")
        return httpx.Response(200)

    async def run():
        task = asyncio.create_task(keepalive.keep_awake("https://x.test", httpx.MockTransport(answer)))
        while len(pings) < 3:
            await asyncio.sleep(0.001)
        task.cancel()
    assert keepalive.INTERVAL_S < 15 * 60 / 2  # one lost ping must not let the instance sleep
    monkeypatch.setattr(keepalive, "INTERVAL_S", 0)
    asyncio.run(asyncio.wait_for(run(), 5))
    assert pings[0] == "https://x.test/health"


def test_health_shows_the_providers_daily_quota(client, api_key, upstream):
    upstream.headers = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "998"}
    client.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": MSG}, headers=auth(api_key))
    quota = client.get("/health").json()["providers"]["groq"]["quota"]
    assert quota == {"openai/gpt-oss-20b": {"requests_per_day": "1000", "remaining": "998"}}
