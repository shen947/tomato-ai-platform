"""Postgres connection pool + a tiny migration runner.

Migrations are plain .sql files applied in filename order. Each file is written to be
idempotent (CREATE ... IF NOT EXISTS), so running them on every start is safe.
"""
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import asyncpg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def clean_url(url: str) -> str:
    """Neon's connection strings carry channel_binding, a libpq-only option that asyncpg would
    pass on to the server as an unknown setting."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "channel_binding"]
    return urlunsplit(parts._replace(query=urlencode(query)))


async def create_pool(database_url: str) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        clean_url(database_url),
        min_size=0, max_size=5,               # free-tier Postgres allows few connections...
        max_inactive_connection_lifetime=60,  # ...and suspends when idle, which kills open ones
        statement_cache_size=0,               # prepared statements do not survive a PgBouncer pooler
    )


async def run_migrations(pool: asyncpg.Pool) -> None:
    # The gateway and both workers do this when they start. The lock makes them take turns, and
    # with the transaction a migration is applied completely or not at all.
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(946)")
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            await conn.execute(path.read_text())
