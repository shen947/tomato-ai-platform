import json
import uuid

import httpx
import pytest

from tests.conftest import auth
from tomato.controlplane.evals import QUEUE, WORKING, score
from tomato.controlplane.prompts import PromptError, PromptVersion
from tomato.seed import DATASET, PROMPT, seed_demo
from tomato.workers.evals import EvalRunner

H = {"X-Requested-With": "tomato"}


@pytest.fixture
def admin(client):
    assert client.post("/admin/api/login", json={"token": "change-me"}).status_code == 200
    return client


def new_prompt(admin, *systems, **settings):
    name = "p-" + uuid.uuid4().hex[:8]
    for text in systems:
        r = admin.post(f"/admin/api/prompts/{name}/versions", headers=H, json={
            "messages": [{"role": "system", "content": text}, {"role": "user", "content": "{{question}}"}], "settings": settings})
        assert r.status_code == 201, r.text
    return name


def ask(client, key, prompt, headers=None, **extra):
    return client.post("/v1/chat/completions", json={"prompt": prompt, **extra}, headers=auth(key, **(headers or {})))


def sent(upstream):
    return upstream.calls[-1][1]


# ---------- registry
def test_live_version_is_used_and_promotion_needs_no_deploy(admin, api_key, upstream):
    name = new_prompt(admin, "Be brief.", "Be kind.")
    question = {"id": name, "variables": {"question": "Hello?"}}
    assert ask(admin, api_key, question).status_code == 400  # nothing is live yet
    for version, text in ((1, "Be brief."), (2, "Be kind."), (1, "Be brief.")):  # the last one is a rollback
        assert admin.post(f"/admin/api/prompts/{name}/promote", json={"version": version}, headers=H).status_code == 200
        r = ask(admin, api_key, question)
        assert r.headers["x-tomato-prompt"] == f"{name}@{version}"
        assert sent(upstream)["messages"] == [{"role": "system", "content": text}, {"role": "user", "content": "Hello?"}]
        assert "prompt" not in sent(upstream)


def test_pinned_version_settings_and_extra_messages(admin, api_key, upstream):
    name = new_prompt(admin, "One.", "Two.", model="gemini-3.5-flash-lite", temperature=0.3)
    ask(admin, api_key, {"id": name, "version": 1, "variables": {"question": "a"}}, model="auto",
        messages=[{"role": "user", "content": "more"}])
    body = sent(upstream)
    assert (body["model"], body["temperature"]) == ("gemini-3.5-flash-lite", 0.3)
    assert [m["content"] for m in body["messages"]] == ["One.", "a", "more"]
    ask(admin, api_key, {"id": name, "version": 1, "variables": {"question": "a"}}, temperature=1)
    assert sent(upstream)["temperature"] == 1  # the request wins over the prompt's settings


@pytest.mark.parametrize("prompt,part", [
    ({"id": "nope"}, "no prompt"), ({"id": "NAME", "version": 1}, "question"), ({"id": "NAME", "version": 9}, "version 9"),
    ({"id": "NAME", "version": "x"}, "number"), ({"version": 1}, "look like"), (5, "look like")])
def test_prompt_mistakes_are_explained(admin, api_key, prompt, part):
    name = new_prompt(admin, "One.")
    prompt = {**prompt, "id": name} if isinstance(prompt, dict) and prompt.get("id") == "NAME" else prompt
    r = ask(admin, api_key, prompt)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_prompt" and part in r.json()["error"]["message"]


def test_values_are_not_expanded_again_and_are_redacted(admin, api_key, upstream):
    v = PromptVersion("p", 1, [{"role": "user", "content": "{{a}} {{ b }}"}], {})
    assert v.render({"a": "{{b}}", "b": 2})[0]["content"] == "{{b}} 2"
    with pytest.raises(PromptError):
        v.render({"a": "x"})
    ask(admin, api_key, {"id": new_prompt(admin, "x"), "version": 1, "variables": {"question": "call 9876543210"}})
    assert sent(upstream)["messages"][1]["content"] == "call [PHONE_1]"


def test_versions_are_validated(admin):
    url = "/admin/api/prompts/ok-name/versions"
    good = [{"role": "user", "content": "x"}]
    for path, body in ((url, {"messages": []}), (url, {"messages": [{"role": "robot", "content": "x"}]}),
                       (url, {"messages": good, "settings": {"tools": []}}),
                       ("/admin/api/prompts/Bad%20Name/versions", {"messages": good})):
        assert admin.post(path, json=body, headers=H).status_code == 400


def test_fallback_can_be_switched_off(client, api_key, upstream):
    upstream.script["groq"] = [500] * 5
    r = client.post("/v1/chat/completions", headers=auth(api_key, **{"X-Tomato-Fallback": "off"}), json={
        "model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503 and {(p, b["model"]) for p, b in upstream.calls} == {("groq", "openai/gpt-oss-20b")}
    r = client.post("/v1/chat/completions", headers=auth(api_key, **{"X-Tomato-Fallback": "off"}), json={
        "model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400


# ---------- evals
@pytest.mark.parametrize("scorer,output,expected,ok", [
    ("exact", " **Approve.** ", "approve", True), ("exact", "I would approve", "approve", False),
    ("contains", "We will Approve it", "approve", True), ("contains", "no", "approve", False),
    ("json", '```json\n{"a": 1, "b": 2}\n```', '{"a": 1}', True), ("json", '{"a": 2}', '{"a": 1}', False),
    ("json", "nope", '{"a": 1}', False)])
def test_scorers(scorer, output, expected, ok):
    assert score(scorer, output, expected) is ok


def run_worker(client, steps=1):
    async def work():
        redis = client.app.state.limiter.redis
        async with httpx.AsyncClient(transport=httpx.ASGITransport(client.app), base_url="http://gateway") as gateway:
            runner = EvalRunner(client.app.state.store.pool, redis, gateway, retry_waits=(0,))
            await runner.prepare()
            for _ in range(steps):
                await runner.step(block_s=0.05)
    client.portal.call(work)


def start(admin, name, dataset, versions=(1, 2), models=("groq/openai/gpt-oss-20b", "gemini/gemini-3.1-flash-lite")):
    r = admin.post("/admin/api/runs", headers=H, json={
        "prompt": name, "versions": list(versions), "models": list(models), "dataset": dataset})
    assert r.status_code == 201, r.text
    return r.json()["id"]


@pytest.fixture
def capitals(admin):
    async def clear():
        await admin.app.state.limiter.redis.delete(QUEUE, WORKING)
        await admin.app.state.store.pool.execute("UPDATE eval_runs SET status = 'failed' WHERE status IN ('queued', 'running')")
    admin.portal.call(clear)
    name = "d-" + uuid.uuid4().hex[:8]
    r = admin.post("/admin/api/datasets", headers=H, json={"name": name, "scorer": "exact", "items": [
        {"variables": {"question": "France"}, "expected": "Paris"}, {"variables": {"question": "Italy"}, "expected": "Rome"}]})
    assert r.status_code == 201, r.text
    return name


def answers(provider, body):
    """Version 2 knows both capitals; version 1 only one of them."""
    question, good = body["messages"][-1]["content"], "Be exact." in body["messages"][0]["content"]
    return "Paris" if question == "France" else "Rome" if good else "Milan"


def test_run_compares_versions_across_models(admin, upstream, capitals):
    upstream.answer = answers
    name = new_prompt(admin, "Answer.", "Be exact.")
    run_id = start(admin, name, capitals)
    run_worker(admin)
    data = admin.get(f"/admin/api/runs/{run_id}").json()
    assert data["run"]["status"] == "done" and len(data["results"]) == 8
    accuracy = {(s["version"], s["model"].split("/")[0]): s["accuracy"] for s in data["summary"]}
    assert accuracy == {(1, "groq"): 0.5, (1, "gemini"): 0.5, (2, "groq"): 1.0, (2, "gemini"): 1.0}
    assert all(s["cost_inr"] > 0 and s["p50_ms"] > 0 and s["tokens"] == 30 for s in data["summary"])


def test_outage_counts_as_failed_not_as_wrong_and_never_as_another_model(admin, upstream, capitals):
    upstream.answer = answers
    upstream.script["gemini"] = [500] * 200
    run_id = start(admin, new_prompt(admin, "Answer.", "Be exact."), capitals, versions=[2])
    run_worker(admin)
    summary = {s["model"].split("/")[0]: s for s in admin.get(f"/admin/api/runs/{run_id}").json()["summary"]}
    assert summary["groq"]["accuracy"] == 1 and summary["gemini"]["accuracy"] is None and summary["gemini"]["failed"] == 2


def test_interrupted_run_continues_where_it_stopped(admin, upstream, capitals):
    upstream.answer = answers
    run_id = start(admin, new_prompt(admin, "Answer.", "Be exact."), capitals)

    async def crash():  # taken by a runner that died after one result
        await admin.app.state.limiter.redis.lmove(QUEUE, WORKING, "RIGHT", "LEFT")
        pool = admin.app.state.store.pool
        await pool.execute("UPDATE eval_runs SET status = 'running' WHERE id = $1", run_id)
        await pool.execute("INSERT INTO eval_results (run_id, version, model, item, correct) VALUES ($1, 1, $2, 1, TRUE)",
                           run_id, "groq/openai/gpt-oss-20b")
    admin.portal.call(crash)
    before = len(upstream.calls)
    run_worker(admin)
    assert len(upstream.calls) - before == 7
    assert admin.get(f"/admin/api/runs/{run_id}").json()["run"]["status"] == "done"


def test_refused_key_is_not_recorded_as_a_result(admin, upstream, capitals):
    run_id = start(admin, new_prompt(admin, "Answer.", "Be exact."), capitals)

    async def work():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(admin.app), base_url="http://gateway") as gateway:
            runner = EvalRunner(admin.app.state.store.pool, admin.app.state.limiter.redis, gateway, retry_waits=(0,))
            await runner.prepare()
            runner.api_key = "tmt_revoked"
            with pytest.raises(ExceptionGroup):
                await runner.step(block_s=0.05)
    admin.portal.call(work)
    assert admin.get(f"/admin/api/runs/{run_id}").json()["results"] == []
    upstream.answer = answers
    run_worker(admin)
    assert admin.get(f"/admin/api/runs/{run_id}").json()["run"]["status"] == "done"


def test_demo_content_is_created_once(admin, upstream, capitals):
    state = admin.app.state

    async def seed():
        await state.store.pool.execute("DELETE FROM prompts WHERE name = $1", PROMPT)
        await state.store.pool.execute("DELETE FROM datasets WHERE name = $1", DATASET)
        for _ in range(2):
            await seed_demo(state.store.pool, state.limiter.redis, state.prompts)
        return await state.store.pool.fetchval("SELECT count(*) FROM eval_runs WHERE prompt = $1", PROMPT)
    assert admin.portal.call(seed) == 1
    prompt = next(p for p in admin.get("/admin/api/prompts").json()["prompts"] if p["name"] == PROMPT)
    assert prompt["live_version"] == 1 and [v["version"] for v in prompt["versions"]] == [2, 1]
    assert prompt["versions"][0]["variables"] == ["order", "complaint"]
