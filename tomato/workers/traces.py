"""Trace worker: Redis stream -> Postgres. Run with `python -m tomato.workers.traces`.

Delivery is at least once. An event is acknowledged only after its row is committed; if the
worker or Postgres dies in between, it is claimed again later, and the primary key makes the
second insert a no-op. It waits on Redis, not Postgres, so an idle Neon database can sleep.
"""
import asyncio
import json
import logging
import os
import socket
import time
from datetime import datetime

import asyncpg
from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError

from ..config import get_settings
from ..db import create_pool, run_migrations
from ..gateway.guardrails import install_log_redaction
from ..gateway.tracing import STREAM

log = logging.getLogger("tomato.workers.traces")
GROUP = "trace-store"
BATCH = 200
CLAIM_AFTER_S = 30
HOUSEKEEPING_S = 3600
KEEP_TRACES = "14 days"

COLUMNS = ("request_id started_at team_id key_id outcome status error_code requested_model policy provider model stream "
           "fallback cache cache_similarity prompt_tokens completion_tokens cost_inr saved_inr latency_ms first_byte_ms "
           "overhead_ms detail prompt session").split()
INSERT = (f"INSERT INTO traces ({', '.join(COLUMNS)}) VALUES ({', '.join(f'${i + 1}' for i in range(len(COLUMNS)))}) "
          "ON CONFLICT (request_id) DO NOTHING")


def to_row(fields: dict) -> tuple | None:
    """None for an event we cannot read: it would fail forever, so it is dropped with a log line."""
    try:
        event = json.loads(fields[b"event"])
        event["started_at"] = datetime.fromisoformat(event["started_at"])
        event["detail"] = json.dumps(event["detail"], ensure_ascii=False).replace("\\u0000", "")
        return tuple(event.get(c) if c in ("prompt", "session") else event[c] for c in COLUMNS)
    except (KeyError, ValueError, TypeError) as e:
        log.error("unreadable trace event dropped: %r", e)
        return None


class TraceWorker:
    def __init__(self, redis: Redis, pool: asyncpg.Pool, claim_after_s: float = CLAIM_AFTER_S):
        self.redis, self.pool = redis, pool
        self.claim_after_s = claim_after_s
        self.name = f"{socket.gethostname()}-{os.getpid()}"
        self.last_housekeeping = 0.0

    async def create_group(self) -> None:
        try:
            await self.redis.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def step(self, block_ms: int = 5000) -> int:
        """Stores one batch: first anything a crashed worker left behind, then new events."""
        claimed = await self.redis.xautoclaim(STREAM, GROUP, self.name, int(self.claim_after_s * 1000), count=BATCH)
        entries = [e for e in claimed[1] if e[1]]
        if not entries:
            fresh = await self.redis.xreadgroup(GROUP, self.name, {STREAM: ">"}, count=BATCH, block=block_ms)
            entries = fresh[0][1] if fresh else []
        if not entries:
            return 0
        rows = [row for _, fields in entries if (row := to_row(fields))]
        await self.pool.executemany(INSERT, rows)
        ids = [entry_id for entry_id, _ in entries]
        await self.redis.xack(STREAM, GROUP, *ids)
        await self.redis.xdel(STREAM, *ids)  # so the stream's length is the backlog
        await self.housekeeping()
        return len(entries)

    async def housekeeping(self) -> None:
        """Only runs after a write, when the database is awake anyway."""
        if time.monotonic() - self.last_housekeeping < HOUSEKEEPING_S and self.last_housekeeping:
            return
        self.last_housekeeping = time.monotonic()
        await self.pool.execute(f"DELETE FROM traces WHERE started_at < now() - interval '{KEEP_TRACES}'")
        await self.pool.execute(f"DELETE FROM shadow_results WHERE created_at < now() - interval '{KEEP_TRACES}'")
        await self.pool.execute("DELETE FROM semantic_cache WHERE expires_at < now()")

    async def run(self) -> None:
        ready = False
        while True:
            try:
                if not ready:
                    await self.create_group()
                    ready = True
                await self.step()
            except (RedisError, asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError) as e:
                log.warning("trace worker: %r, retrying", e)
                ready = False  # Redis may have been wiped, and the group with it
                await asyncio.sleep(3)


async def main() -> None:
    settings = get_settings()
    install_log_redaction()
    pool = await create_pool(settings.database_url)
    await run_migrations(pool)
    redis = Redis.from_url(settings.redis_url, socket_timeout=15, socket_connect_timeout=5)
    log.info("trace worker started")
    await TraceWorker(redis, pool).run()


if __name__ == "__main__":
    asyncio.run(main())
