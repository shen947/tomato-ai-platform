"""Usage accounting: reads token counts from providers and keeps the ledger in Postgres."""
import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import asyncpg

log = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))  # budgets are monthly, in Indian time


def month_start(now: datetime | None = None) -> datetime:
    now = now or datetime.now(IST)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.prompt_tokens + other.prompt_tokens,
                     self.completion_tokens + other.completion_tokens, self.estimated or other.estimated)


def parse_usage(raw: dict | None) -> Usage | None:
    """Provider usage block -> Usage. A provider may leave thinking tokens out of
    completion_tokens while counting them in total_tokens; they are billed as output, so
    whatever total has on top of the prompt counts as completion."""
    if not raw:
        return None
    prompt = raw.get("prompt_tokens") or 0
    completion = max(raw.get("completion_tokens") or 0, (raw.get("total_tokens") or 0) - prompt)
    return Usage(prompt, completion)


def estimate_prompt_tokens(body: dict) -> int:
    """About 4 characters per token. Used for reservations and hung-up streams, never when the
    provider reported real numbers."""
    return len(json.dumps([body.get("messages"), body.get("tools")], ensure_ascii=False)) // 4 + 1


class Ledger:
    """Writes happen in background tasks, so Postgres latency never reaches the caller."""

    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool
        self._tasks: set[asyncio.Task] = set()

    def spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)  # keep a reference, or Python may garbage-collect a running task
        task.add_done_callback(self._tasks.discard)
        return task

    async def drain(self) -> None:
        while tasks := list(self._tasks):
            await asyncio.gather(*tasks, return_exceptions=True)
            # Remove them here: awaiting finished tasks does not yield to the event loop, so
            # their done-callbacks might never get to run and this would loop forever.
            self._tasks.difference_update(tasks)

    async def insert(self, request_id: str, team_id: str, key_id: str, provider: str, model: str,
                     usage: Usage, cost_inr: float, kind: str = "chat") -> None:
        for attempt in range(3):
            try:
                await self.pool.execute(
                    """INSERT INTO usage_ledger (request_id, team_id, key_id, provider, model,
                                                 prompt_tokens, completion_tokens, cost_inr, estimated, kind)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) ON CONFLICT (request_id) DO NOTHING""",
                    request_id, team_id, key_id, provider, model,
                    usage.prompt_tokens, usage.completion_tokens, round(cost_inr, 8), usage.estimated, kind)
                return
            except (asyncpg.PostgresError, OSError) as e:
                log.warning("ledger write %s failed (try %d): %s", request_id, attempt + 1, e)
                await asyncio.sleep(0.5 * 2 ** attempt)
        log.error("ledger write %s lost: team=%s tokens=%d inr=%.8f",
                  request_id, team_id, usage.total_tokens, cost_inr)

    async def month_to_date(self, team_id: str) -> tuple[int, float]:
        """(tokens, ₹) used by a team this month."""
        row = await self.pool.fetchrow(
            """SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens,
                      COALESCE(SUM(cost_inr), 0) AS inr
               FROM usage_ledger WHERE team_id = $1 AND created_at >= $2 AND kind = 'chat'""",
            team_id, month_start())
        return int(row["tokens"]), float(row["inr"])
