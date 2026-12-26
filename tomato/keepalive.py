"""Keeps the free Render instance awake, day and night.

Render's free plan stops a service after 15 minutes without traffic, and while it sleeps, requests
from scripts get a 502 instead of waking it. So it calls its own public address every 5 minutes.
Cost: about 744 of the 750 free hours that the whole workspace gets in a 31-day month.
"""
import asyncio
import logging

import httpx

log = logging.getLogger(__name__)
INTERVAL_S = 300


async def keep_awake(url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
    async with httpx.AsyncClient(timeout=30, transport=transport) as client:
        while True:
            await asyncio.sleep(INTERVAL_S)
            try:
                await client.get(f"{url}/health")
            except httpx.HTTPError as e:
                log.warning("keep-alive ping failed: %r", e)
