"""Keeps the free Render instance awake during the day.

Render's free plan stops a service after 15 minutes without traffic, and gives the whole
workspace 750 hours a month. Awake from 08:00 to 02:00 IST is at most 558 hours, which leaves
room for the other services. A sleeping instance cannot wake itself, so in the morning (and
after a crash) .github/workflows/wake.yml does that.
"""
import asyncio
import logging
from datetime import datetime

import httpx

from .gateway.usage import IST

log = logging.getLogger(__name__)
INTERVAL_S = 600


def awake_hours(now: datetime) -> bool:
    return now.hour >= 8 or now.hour < 2


async def keep_awake(url: str) -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        while True:
            await asyncio.sleep(INTERVAL_S)
            if awake_hours(datetime.now(IST)):
                try:
                    await client.get(f"{url}/health")
                except httpx.HTTPError as e:
                    log.warning("keep-alive ping failed: %r", e)
