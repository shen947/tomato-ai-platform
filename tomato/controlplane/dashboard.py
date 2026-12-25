"""Observability API and page: /dashboard, /api/metrics, /api/traces.

With PUBLIC_DASHBOARD=true anyone may read numbers and trace metadata (this deployment is a
demo). Prompt and answer previews always need the admin token, even though they are redacted.
"""
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from redis.exceptions import RedisError

from ..gateway.tracing import STREAM
from .admin import current_role

router = APIRouter()
PAGE_HEADERS = {
    "cache-control": "no-cache",
    "content-security-policy": "default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                               "connect-src 'self'; img-src data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"}
PAGE = Path(__file__).parent.parent / "static" / "dashboard.html"
BUCKETS = {1: 120, 6: 600, 24: 3600, 168: 6 * 3600}  # window in hours -> bucket in seconds

# Response times of answers that came from a model. Cache hits take a few milliseconds and would
# make the models look faster than they are.
PERCENTILES = """
    percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE outcome = 'ok' AND provider IS NOT NULL) AS p50,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE outcome = 'ok' AND provider IS NOT NULL) AS p95"""
COUNTS = """
    count(*) AS requests,
    count(*) FILTER (WHERE outcome = 'ok') AS ok,
    count(*) FILTER (WHERE outcome = 'error') AS errors,
    count(*) FILTER (WHERE outcome IN ('limited', 'blocked', 'caller_error', 'client_gone')) AS refused,
    count(*) FILTER (WHERE cache LIKE 'hit%') AS cache_hits,
    count(*) FILTER (WHERE cache = 'miss') AS cache_misses,
    COALESCE(sum(cost_inr), 0)::float8 AS spend_inr,
    COALESCE(sum(saved_inr), 0)::float8 AS saved_inr,
    COALESCE(sum(prompt_tokens + completion_tokens), 0)::bigint AS tokens"""


async def viewer(request: Request, authorization: str | None = Header(default=None)) -> bool:
    """Returns whether the caller is the admin (session cookie, or the token for scripts); 401 if
    they may not look at all."""
    role = current_role(request)
    if role == "admin":
        return True
    if authorization and request.app.state.sessions.check_admin_token(authorization.removeprefix("Bearer ").strip()):
        return True
    if role is None:
        raise HTTPException(401, "Admin token required.")
    return False


def _numbers(row) -> dict:
    out = dict(row)
    looked_up = out["cache_hits"] + out["cache_misses"]
    out["cache_hit_rate"] = out["cache_hits"] / looked_up if looked_up else None
    out["error_rate"] = out["errors"] / out["requests"] if out["requests"] else None
    return out


@router.get("/dashboard", include_in_schema=False)
async def page():
    return FileResponse(PAGE, media_type="text/html", headers=PAGE_HEADERS)


@router.get("/api/metrics")
async def metrics(request: Request, hours: int = Query(default=24), _: bool = Depends(viewer)):
    if hours not in BUCKETS:
        raise HTTPException(400, f"hours must be one of {sorted(BUCKETS)}")
    state = request.app.state
    cached = state.metrics_cache.get(hours)
    if cached and time.monotonic() - cached[0] < 5:  # many open dashboards, one set of queries
        return cached[1]
    step = BUCKETS[hours]
    now = datetime.now(timezone.utc)
    end = int(now.timestamp()) // step * step + step
    start = end - hours * 3600
    since = datetime.fromtimestamp(start, timezone.utc)

    async with state.store.pool.acquire() as db:
        total = await db.fetchrow(f"""
            SELECT {COUNTS}, {PERCENTILES},
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY overhead_ms) FILTER (WHERE outcome = 'ok') AS overhead_p95,
                   count(*) FILTER (WHERE fallback) AS fallbacks
            FROM traces WHERE started_at >= $1""", since)
        series = await db.fetch(f"""
            SELECT floor(extract(epoch FROM started_at) / $2)::bigint * $2 AS t, {COUNTS}, {PERCENTILES}
            FROM traces WHERE started_at >= $1 GROUP BY 1""", since, step)
        teams = await db.fetch(f"""
            SELECT t.team_id, COALESCE(max(teams.name), 'deleted team') AS name, {COUNTS}, {PERCENTILES}
            FROM (SELECT * FROM traces WHERE started_at >= $1) t LEFT JOIN teams ON teams.id = t.team_id
            GROUP BY t.team_id ORDER BY spend_inr DESC, requests DESC LIMIT 50""", since)
        models = await db.fetch(f"""
            SELECT provider || '/' || model AS model, {COUNTS}, {PERCENTILES}
            FROM traces WHERE started_at >= $1 AND provider IS NOT NULL GROUP BY 1 ORDER BY requests DESC""", since)
        platform = await db.fetch("""
            SELECT kind, count(*) AS calls, sum(cost_inr)::float8 AS spend_inr FROM usage_ledger
            WHERE created_at >= $1 AND kind <> 'chat' GROUP BY kind ORDER BY kind""", since)

    by_time = {row["t"]: _numbers(row) for row in series}
    empty = {"requests": 0, "ok": 0, "errors": 0, "refused": 0, "p50": None, "p95": None, "spend_inr": 0.0}
    try:
        backlog = await state.tracer.redis.xlen(STREAM)
    except RedisError:
        backlog = None
    result = {
        "hours": hours, "bucket_s": step, "generated_at": now.isoformat(),
        "total": _numbers(total),
        "series": [{**empty, **by_time.get(t, {}), "t": t} for t in range(start, end, step)],
        "teams": [_numbers(r) for r in teams], "models": [_numbers(r) for r in models],
        "platform_calls": [dict(r) for r in platform],
        "traces_waiting": backlog, "traces_dropped": state.tracer.dropped,
        "providers": {name: breaker.snapshot() for name, breaker in state.router.breakers.items()}}
    state.metrics_cache[hours] = (time.monotonic(), result)
    return result


SUMMARY = """request_id, started_at, t.team_id, teams.name AS team, outcome, status, error_code, requested_model, provider,
             prompt, session, model, stream, fallback, cache, cache_similarity, prompt_tokens, completion_tokens, cost_inr::float8,
             saved_inr::float8, latency_ms, first_byte_ms, overhead_ms"""


@router.get("/api/traces")
async def traces(request: Request, limit: int = Query(default=50, ge=1, le=200), team_id: str | None = None,
                 session: str | None = None, outcome: str | None = None, hours: int = Query(default=24, ge=1, le=336), _: bool = Depends(viewer)):
    rows = await request.app.state.store.pool.fetch(
        f"""SELECT {SUMMARY} FROM traces t LEFT JOIN teams ON teams.id = t.team_id
            WHERE started_at >= $1 AND ($2::text IS NULL OR t.team_id = $2) AND ($3::text IS NULL OR outcome = $3)
                  AND ($5::text IS NULL OR session = $5)
            ORDER BY started_at DESC LIMIT $4""",
        datetime.now(timezone.utc) - timedelta(hours=hours), team_id, outcome, limit, session)
    return {"traces": [dict(r) for r in rows]}


@router.get("/api/traces/{request_id}")
async def trace(request: Request, request_id: str, is_admin: bool = Depends(viewer)):
    row = await request.app.state.store.pool.fetchrow(
        f"SELECT {SUMMARY}, policy, detail FROM traces t LEFT JOIN teams ON teams.id = t.team_id WHERE request_id = $1",
        request_id)
    if row is None:
        raise HTTPException(404, "No such trace (it can take a second to arrive).")
    detail = json.loads(row["detail"])
    if not is_admin:
        detail.pop("input", None)
        detail.pop("output", None)
        for attempt in detail["attempts"]:
            attempt.pop("error", None)
    return {**dict(row), "detail": detail, "previews_hidden": not is_admin}
