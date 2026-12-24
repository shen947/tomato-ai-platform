"""Evals: datasets, runs and how answers are scored. The work itself is done by a separate
process, tomato/workers/evals.py."""
import json
import re
import uuid

import asyncpg
from redis.asyncio import Redis

from ..gateway.guardrails import parse_json
from .prompts import NAME, PromptError

QUEUE = "evals:queue"      # Redis lists of run ids
WORKING = "evals:working"  # taken, not finished; put back when the runner restarts
SCORERS = {"exact": "the answer is the expected text, ignoring case, spaces and final punctuation",
           "contains": "the expected text appears in the answer",
           "json": "the answer is JSON and has every expected field with the same value"}
MAX_ITEMS = 100


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip("\"'`*.!").strip().casefold()


def score(scorer: str, output: str, expected: str) -> bool:
    if scorer == "exact":
        return _plain(output) == _plain(expected)
    if scorer == "contains":
        return _plain(expected) in _plain(output)
    try:
        got, want = parse_json(output), json.loads(expected)
    except ValueError:
        return False
    if not isinstance(want, dict):
        return got == want
    return isinstance(got, dict) and all(k in got and got[k] == v for k, v in want.items())


async def create_dataset(pool: asyncpg.Pool, name: str, scorer: str, items: list[dict], description: str = "") -> None:
    if not NAME.fullmatch(name):
        raise PromptError("A dataset name has lower-case letters, digits, '-' and '_' (at most 64).")
    if scorer not in SCORERS:
        raise PromptError(f"scorer must be one of: {', '.join(SCORERS)}.")
    if not 1 <= len(items) <= MAX_ITEMS or not all(
            isinstance(i.get("variables"), dict) and isinstance(i.get("expected"), str) for i in items):
        raise PromptError(f"A dataset has 1 to {MAX_ITEMS} items like {{variables: {{...}}, expected: '...'}}.")
    async with pool.acquire() as db, db.transaction():
        try:
            await db.execute("INSERT INTO datasets (name, scorer, description) VALUES ($1, $2, $3)", name, scorer, description)
        except asyncpg.UniqueViolationError:
            raise PromptError(f"There already is a dataset '{name}'.") from None
        await db.executemany(
            "INSERT INTO dataset_items (dataset, item, variables, expected) VALUES ($1, $2, $3::jsonb, $4)",
            [(name, n, json.dumps(i["variables"], ensure_ascii=False), i["expected"]) for n, i in enumerate(items, 1)])


async def create_run(pool: asyncpg.Pool, redis: Redis, prompt: str, versions: list[int], models: list[str],
                     dataset: str, created_by: str) -> str:
    versions, models = list(dict.fromkeys(versions)), list(dict.fromkeys(models))
    if not 1 <= len(versions) <= 4 or not 1 <= len(models) <= 4:
        raise PromptError("Choose 1 to 4 versions and 1 to 4 models.")
    found = await pool.fetchval("SELECT count(*) FROM prompt_versions WHERE prompt = $1 AND version = ANY($2)", prompt, versions)
    if found != len(versions):
        raise PromptError("Not every chosen version exists.")
    if not await pool.fetchval("SELECT 1 FROM datasets WHERE name = $1", dataset):
        raise PromptError(f"There is no dataset '{dataset}'.")
    run_id = "run_" + uuid.uuid4().hex[:12]
    await pool.execute(
        "INSERT INTO eval_runs (id, prompt, versions, models, dataset, created_by) VALUES ($1, $2, $3, $4, $5, $6)",
        run_id, prompt, versions, models, dataset, created_by)
    await redis.lpush(QUEUE, run_id)  # if this is lost, the runner finds the row when it starts
    return run_id


async def summarise(pool: asyncpg.Pool, run_id: str) -> list[dict]:
    """One line per version and model. Accuracy only counts answers that arrived; `failed` says
    how many did not, so an outage does not look like a bad prompt."""
    rows = await pool.fetch(
        """SELECT version, model, count(*) AS items, count(correct) AS answered, count(*) FILTER (WHERE correct) AS correct,
                  count(error) AS failed, avg(correct::int)::float8 AS accuracy,
                  percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
                  percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
                  COALESCE(sum(cost_inr), 0)::float8 AS cost_inr, avg(cost_inr)::float8 AS cost_per_answer_inr,
                  COALESCE(sum(tokens), 0)::bigint AS tokens
           FROM eval_results WHERE run_id = $1 GROUP BY version, model ORDER BY model, version""", run_id)
    return [dict(r) for r in rows]
