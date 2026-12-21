"""Postgres connection pool + a tiny migration runner.

Migrations are plain .sql files applied in filename order. Each file is written to be
idempotent (CREATE ... IF NOT EXISTS), so running them on every start is safe.
"""
from pathlib import Path

import asyncpg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


async def create_pool(database_url: str) -> asyncpg.Pool:
    # Small pool: free-tier Postgres allows few connections.
    return await asyncpg.create_pool(database_url, min_size=1, max_size=5)


async def run_migrations(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            await conn.execute(path.read_text())
