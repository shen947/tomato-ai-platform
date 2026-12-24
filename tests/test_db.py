import asyncio

import asyncpg

from tests.test_traces import DB
from tomato.db import create_pool, run_migrations


def test_processes_can_start_together_on_an_empty_database():
    async def run():
        admin = await asyncpg.connect(DB)
        await admin.execute("DROP DATABASE IF EXISTS tomato_empty")
        await admin.execute("CREATE DATABASE tomato_empty")
        pools = [await create_pool(DB.rsplit("/", 1)[0] + "/tomato_empty") for _ in range(4)]
        try:
            await asyncio.gather(*(run_migrations(p) for p in pools))
            return await pools[0].fetchval("SELECT count(*) FROM pg_tables WHERE tablename IN ('teams', 'eval_runs')")
        finally:
            for p in pools:
                await p.close()
            await admin.execute("DROP DATABASE tomato_empty")
            await admin.close()
    assert asyncio.run(run()) == 2
