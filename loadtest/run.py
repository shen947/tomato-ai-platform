"""Load test: N streams at the same time, straight to the provider and through the gateway.

    python -m loadtest.run --gateway http://localhost:8000 --provider http://localhost:9100

Overhead = time to the first token through the gateway, minus the same time without it. Every
question is different, so the cache never answers; a new team is made for the run.
"""
import argparse
import asyncio
import json
import statistics
import time
import uuid

import httpx


def percentile(values: list[float], p: float) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * p))]


async def one_stream(client: httpx.AsyncClient, url: str, headers: dict) -> tuple[float, float, bool]:
    """(ms to first token, ms in total, complete)"""
    body = {"model": "auto", "stream": True, "messages": [{"role": "user", "content": f"Question {uuid.uuid4()}"}]}
    started, first, ok = time.perf_counter(), None, False
    try:
        async with client.stream("POST", url, json=body, headers=headers) as r:
            async for line in r.aiter_lines():
                if line:
                    first = first or time.perf_counter()
                    ok = r.status_code == 200 and line == "data: [DONE]"
    except httpx.HTTPError:
        ok = False
    done = time.perf_counter()
    return ((first or done) - started) * 1000, (done - started) * 1000, ok


async def load(url: str, headers: dict, streams: int, seconds: float) -> list[tuple[float, float, bool]]:
    """Keeps `streams` streams open all the time: a finished one is replaced at once."""
    results = []
    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(max_connections=streams)) as client:
        end = time.monotonic() + seconds

        async def user(n: int) -> None:
            await asyncio.sleep(n / streams * 1.5)  # people do not all press Enter in the same millisecond
            while time.monotonic() < end:
                results.append(await one_stream(client, url, headers))
        await asyncio.gather(*(user(n) for n in range(streams)))
    return results


async def burst(url: str, headers: dict, streams: int) -> list[tuple[float, float, bool]]:
    """The worst case: all streams start in the same instant."""
    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(max_connections=streams)) as client:
        await asyncio.gather(*(client.get(url.rsplit("/", 2)[0] + "/") for _ in range(streams)), return_exceptions=True)
        return await asyncio.gather(*(one_stream(client, url, headers) for _ in range(streams)))


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", default="http://localhost:8000")
    parser.add_argument("--provider", default="http://localhost:9100")
    parser.add_argument("--streams", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=15)
    args = parser.parse_args()
    async with httpx.AsyncClient() as client:
        key = (await client.post(f"{args.gateway}/api/eval/team", json={"rpm": 100000})).json()["api_key"]
    direct = (f"{args.provider}/chat/completions", {})
    through = (f"{args.gateway}/v1/chat/completions", {"Authorization": f"Bearer {key}", "X-Tomato-Cache": "bypass"})

    out = {}
    for name, run in (("steady", lambda u, h: load(u, h, args.streams, args.seconds)),
                      ("burst", lambda u, h: burst(u, h, args.streams))):
        base, gateway = await run(*direct), await run(*through)
        b, g = [r[0] for r in base], [r[0] for r in gateway]
        out[name] = {"streams": args.streams, "requests": len(gateway), "incomplete": sum(not r[2] for r in gateway),
                     "first_token_direct_p50_ms": round(statistics.median(b)), "first_token_gateway_p50_ms": round(statistics.median(g)),
                     "overhead_p50_ms": round(statistics.median(g) - statistics.median(b), 1),
                     "overhead_p95_ms": round(percentile(g, .95) - percentile(b, .95), 1)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
