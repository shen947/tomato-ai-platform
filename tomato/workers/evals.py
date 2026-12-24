"""Eval runner: runs prompt versions against models. Run with `python -m tomato.workers.evals`.

It is an ordinary client of the gateway, with a team of its own, so evals have limits, traces and
costs like everything else. Two things differ per request: no cache, and no fallback - an answer
from another model would silently be counted for the wrong one.

Interrupted runs continue: every result is stored as it arrives and skipped the next time.
"""
import asyncio
import json
import logging
import os
import time

import asyncpg
import httpx
from redis.asyncio import Redis
from redis.exceptions import RedisError

from ..config import get_settings
from ..controlplane.evals import QUEUE, WORKING, score
from ..controlplane.prompts import PromptError, PromptRegistry
from ..controlplane.store import ControlPlaneStore
from ..db import create_pool, run_migrations
from ..gateway.guardrails import install_log_redaction, message_text

log = logging.getLogger("tomato.workers.evals")
TEAM_NAME = "platform-evals"
RETRY_WAITS_S = (5, 15, 30)  # free tiers refuse bursts, so a refused call is worth waiting for


class KeyRefused(Exception):
    pass


class EvalRunner:
    def __init__(self, pool: asyncpg.Pool, redis: Redis, gateway: httpx.AsyncClient, retry_waits=RETRY_WAITS_S):
        self.pool, self.redis, self.gateway = pool, redis, gateway
        self.prompts = PromptRegistry(pool)
        self.retry_waits = retry_waits
        self.api_key = ""

    async def prepare(self) -> None:
        """A fresh API key on every start: it only ever exists in this process's memory. Keys of
        the last hour stay valid, because during a deploy the old runner is still working."""
        store = ControlPlaneStore(self.pool)
        team_id = await self.pool.fetchval("SELECT id FROM teams WHERE is_system AND name = $1", TEAM_NAME)
        if team_id is None:
            team_id = (await store.create_team(TEAM_NAME, cache_enabled=False, is_system=True, created_by="system")).id
        await self.pool.execute(
            "UPDATE api_keys SET revoked = TRUE WHERE team_id = $1 AND created_at < now() - interval '1 hour'", team_id)
        _, self.api_key = await store.create_key(team_id)
        # Whatever a previous runner (or a wiped Redis) left unfinished
        await self.redis.delete(WORKING)
        queued = {x.decode() for x in await self.redis.lrange(QUEUE, 0, -1)}
        for row in await self.pool.fetch(
                "SELECT id FROM eval_runs WHERE status IN ('queued', 'running') ORDER BY created_at"):
            if row["id"] not in queued:
                await self.redis.lpush(QUEUE, row["id"])

    async def step(self, block_s: float = 5) -> bool:
        taken = await self.redis.blmove(QUEUE, WORKING, block_s, "RIGHT", "LEFT")
        if taken is None:
            return False
        run_id = taken.decode()
        try:
            await self.execute(run_id)
        except PromptError as e:
            await self._finish(run_id, "failed", str(e))
        await self.redis.lrem(WORKING, 0, run_id)
        return True

    async def _finish(self, run_id: str, status: str, error: str | None = None) -> None:
        await self.pool.execute("UPDATE eval_runs SET status = $2, error = $3, finished_at = now() WHERE id = $1",
                                run_id, status, error)

    async def execute(self, run_id: str) -> None:
        run = await self.pool.fetchrow(
            """UPDATE eval_runs r SET status = 'running' FROM datasets d
               WHERE r.id = $1 AND d.name = r.dataset AND r.status IN ('queued', 'running') RETURNING r.*, d.scorer""", run_id)
        if run is None:
            return  # deleted or already finished
        items = await self.pool.fetch(
            "SELECT item, variables, expected FROM dataset_items WHERE dataset = $1 ORDER BY item", run["dataset"])
        done = {tuple(r) for r in await self.pool.fetch(
            "SELECT version, model, item FROM eval_results WHERE run_id = $1", run_id)}
        for version in run["versions"]:
            await self.prompts.get(run["prompt"], version)  # fail early if it is gone

        async def one_model(model: str) -> None:
            # Alternate the versions, so that a slow minute of the provider hits both alike.
            for item in items:
                for version in run["versions"]:
                    if (version, model, item["item"]) not in done:
                        await self._one(run, version, model, item)
        # Models run side by side, calls to one model one after another: quotas are per model.
        async with asyncio.TaskGroup() as group:
            for model in run["models"]:
                group.create_task(one_model(model))
        answered = await self.pool.fetchval("SELECT count(correct) FROM eval_results WHERE run_id = $1", run_id)
        await self._finish(run_id, "done" if answered else "failed", None if answered else "No model gave an answer.")

    async def _one(self, run, version: int, model: str, item) -> None:
        body = {"model": model, "prompt": {"id": run["prompt"], "version": version, "variables": json.loads(item["variables"])}}
        headers = {"Authorization": f"Bearer {self.api_key}", "X-Tomato-Cache": "bypass", "X-Tomato-Fallback": "off"}
        output = correct = latency = cost = tokens = request_id = error = None
        for wait in (*self.retry_waits, None):
            started = time.perf_counter()
            try:
                r = await self.gateway.post("/v1/chat/completions", json=body, headers=headers)
                latency = (time.perf_counter() - started) * 1000
                request_id, data = r.headers.get("x-request-id"), r.json()
                if r.status_code == 200:
                    output, error = message_text(data), None
                    correct = score(run["scorer"], output, item["expected"])
                    cost, tokens = float(r.headers["x-tomato-cost-inr"]), data["usage"]["total_tokens"]
                    break
                if r.status_code == 401:
                    raise KeyRefused("the gateway refused the runner's key")  # says nothing about the prompt
                error = f"{r.status_code}: {data.get('error', {}).get('message', '')}"[:300]
                if r.status_code < 500 and r.status_code != 429:
                    break  # our own mistake: trying again will not help
            except (httpx.HTTPError, ValueError, KeyError) as e:
                error = f"{type(e).__name__}: {e}"[:300]
            if wait is not None:
                await asyncio.sleep(wait)
        await self.pool.execute(
            """INSERT INTO eval_results (run_id, version, model, item, output, correct, latency_ms, cost_inr, tokens, request_id, error)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11) ON CONFLICT DO NOTHING""",
            run["id"], version, model, item["item"], output, correct, latency if correct is not None else None,
            cost, tokens, request_id, error)

    async def run(self) -> None:
        ready = False
        while True:
            try:
                if not ready:
                    await self.prepare()
                    ready = True
                await self.step()
            except (RedisError, asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError, ExceptionGroup) as e:
                log.warning("eval runner: %r, retrying", e)
                ready = False
                await asyncio.sleep(5)


async def main() -> None:
    settings = get_settings()
    install_log_redaction()
    pool = await create_pool(settings.database_url)
    await run_migrations(pool)
    redis = Redis.from_url(settings.redis_url, socket_timeout=15, socket_connect_timeout=5)
    url = settings.gateway_url or f"http://127.0.0.1:{os.environ.get('PORT', '8000')}"
    async with httpx.AsyncClient(base_url=url, timeout=60) as gateway:
        log.info("eval runner started, gateway at %s", url)
        await EvalRunner(pool, redis, gateway).run()


if __name__ == "__main__":
    asyncio.run(main())
