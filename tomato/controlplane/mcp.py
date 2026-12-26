"""MCP server over the platform: an assistant can ask "which team spent the most yesterday?".

Streamable HTTP at /mcp, without sessions: every request is one JSON-RPC message with one JSON
answer, so any instance can answer it. All tools only read. The rules are those of the dashboard:
open if PUBLIC_DASHBOARD=true, otherwise with the admin token as Bearer. Prompts and answers of
users are never returned.
"""
import json
import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from ..gateway.usage import IST, month_start
from .dashboard import viewer
from .evals import summarise

log = logging.getLogger(__name__)
router = APIRouter()
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
PERIODS = ("today", "yesterday", "last_7_days", "this_month")


class BadArguments(Exception):
    """The message is shown to the model, so that it can correct itself."""


def period_bounds(period: str, now: datetime | None = None) -> tuple[datetime, datetime]:
    """Whole days in Indian time, like the budgets."""
    now = now or datetime.now(IST)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "yesterday":
        return today - timedelta(days=1), today
    return {"today": today, "last_7_days": today - timedelta(days=6), "this_month": month_start(now)}[period], now


async def spend_by_team(state, period: str = "yesterday") -> dict:
    start, end = period_bounds(period)
    rows = await state.store.pool.fetch(
        """SELECT COALESCE(t.name, 'deleted team') AS team, l.team_id, count(*) AS requests,
                  sum(prompt_tokens + completion_tokens)::bigint AS tokens, round(sum(cost_inr), 4)::float8 AS spent_inr
           FROM usage_ledger l LEFT JOIN teams t ON t.id = l.team_id
           WHERE l.kind = 'chat' AND l.created_at >= $1 AND l.created_at < $2
           GROUP BY t.name, l.team_id ORDER BY sum(cost_inr) DESC LIMIT 50""", start, end)
    return {"period": period, "from": start.isoformat(), "to": end.isoformat(), "teams_highest_spend_first": [dict(r) for r in rows]}


async def budgets(state) -> dict:
    rows = await state.store.pool.fetch(
        """SELECT t.name AS team, t.id AS team_id, t.budget_inr::float8, t.token_budget, t.rpm_limit,
                  COALESCE(sum(l.cost_inr), 0)::float8 AS spent_inr,
                  COALESCE(sum(l.prompt_tokens + l.completion_tokens), 0)::bigint AS tokens_used
           FROM teams t LEFT JOIN usage_ledger l ON l.team_id = t.id AND l.kind = 'chat' AND l.created_at >= $1
           WHERE t.budget_inr IS NOT NULL OR t.token_budget IS NOT NULL
           GROUP BY t.id ORDER BY GREATEST(COALESCE(sum(l.cost_inr) / NULLIF(t.budget_inr, 0), 0),
               COALESCE(sum(l.prompt_tokens + l.completion_tokens) / NULLIF(t.token_budget, 0)::numeric, 0)) DESC LIMIT 50""",
        month_start())
    return {"month": f"{month_start():%B %Y}", "teams_nearest_to_their_limit_first": [dict(r) for r in rows]}


async def platform_health(state, hours: int = 24) -> dict:
    rows = await state.store.pool.fetch(
        """SELECT provider || '/' || model AS model, count(*) AS requests, count(*) FILTER (WHERE outcome = 'error') AS errors,
                  round(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE outcome = 'ok')) AS p50_ms,
                  round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE outcome = 'ok')) AS p95_ms
           FROM traces WHERE started_at >= $1 AND provider IS NOT NULL GROUP BY 1 ORDER BY requests DESC""", _since(hours))
    total = await state.store.pool.fetchrow(
        """SELECT count(*) AS requests, count(*) FILTER (WHERE outcome = 'error') AS errors,
                  count(*) FILTER (WHERE fallback) AS answered_by_a_fallback, count(*) FILTER (WHERE cache LIKE 'hit%') AS answered_from_cache
           FROM traces WHERE started_at >= $1""", _since(hours))
    return {"hours": hours, "circuit_breakers": {n: b.snapshot() for n, b in state.router.breakers.items()},
            "total": dict(total), "models": [dict(r) for r in rows]}


async def recent_failures(state, hours: int = 24, team_id: str | None = None) -> dict:
    rows = await state.store.pool.fetch(
        """SELECT request_id, started_at, COALESCE(teams.name, 'deleted team') AS team, outcome, status, error_code, requested_model
           FROM traces t LEFT JOIN teams ON teams.id = t.team_id
           WHERE started_at >= $1 AND outcome <> 'ok' AND ($2::text IS NULL OR t.team_id = $2)
           ORDER BY started_at DESC LIMIT 30""", _since(hours), team_id)
    return {"hours": hours, "latest_first": [dict(r) for r in rows]}


async def prompts_and_evals(state) -> dict:
    db = state.store.pool
    prompts = await db.fetch("""SELECT p.name, p.live_version, max(v.version) AS latest_version
                                FROM prompts p JOIN prompt_versions v ON v.prompt = p.name GROUP BY p.name ORDER BY p.name""")
    run = await db.fetchrow("SELECT id, prompt, dataset, status, created_at FROM eval_runs ORDER BY created_at DESC LIMIT 1")
    return {"prompts": [dict(r) for r in prompts],
            "latest_eval_run": {**dict(run), "results": await summarise(db, run["id"])} if run else None}


def _since(hours: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=hours)


HOURS = {"type": "integer", "minimum": 1, "maximum": 336, "default": 24}
TOOLS = {f.__name__: (f, description, properties) for f, description, properties in [
    (spend_by_team, "Requests, tokens and spend in rupees of every team, highest spend first. Days are in Indian time.",
     {"period": {"type": "string", "enum": list(PERIODS), "default": "yesterday"}}),
    (budgets, "Teams with a monthly budget: what they used this month, those nearest to their limit first.", {}),
    (platform_health, "Circuit breaker of each provider, and requests, errors and response times per model.", {"hours": HOURS}),
    (recent_failures, "The latest requests that failed or were refused, with the reason.",
     {"hours": HOURS, "team_id": {"type": "string", "description": "Only this team. Ids come from spend_by_team."}}),
    (prompts_and_evals, "Live version of every prompt, and accuracy, time and cost from the latest eval run.", {}),
]}


def check(arguments, properties: dict) -> dict:
    if not isinstance(arguments, dict):
        raise BadArguments("arguments must be an object.")
    for name, value in arguments.items():
        rule = properties.get(name)
        if rule is None:
            raise BadArguments(f"Unknown argument {name!r}. Known: {', '.join(properties) or 'none'}.")
        if "enum" in rule and value not in rule["enum"]:
            raise BadArguments(f"{name} must be one of: {', '.join(rule['enum'])}.")
        if rule["type"] == "integer" and (type(value) is not int or not rule["minimum"] <= value <= rule["maximum"]):
            raise BadArguments(f"{name} must be a whole number from {rule['minimum']} to {rule['maximum']}.")
        if rule["type"] == "string" and not isinstance(value, str):
            raise BadArguments(f"{name} must be text.")
    return arguments


async def call_tool(state, params: dict) -> dict:
    function, _, properties = TOOLS[params["name"]]
    try:
        result = await function(state, **check(params.get("arguments") or {}, properties))
    except BadArguments as e:
        return {"content": [{"type": "text", "text": str(e)}], "isError": True}
    except Exception:
        log.exception("MCP tool %s failed", params["name"])
        return {"content": [{"type": "text", "text": "The platform could not answer this right now."}], "isError": True}
    text = json.dumps(result, ensure_ascii=False, default=str)
    return {"content": [{"type": "text", "text": text}], "structuredContent": json.loads(text), "isError": False}


def error(id_, code: int, message: str, status: int = 200) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}, status_code=status)


@router.post("/mcp")
async def mcp(request: Request, _: bool = Depends(viewer)):
    try:
        message = await request.json()
    except ValueError:
        return error(None, -32700, "This is not JSON.", 400)
    if not isinstance(message, dict) or not isinstance(message.get("method"), str):
        return error(None, -32600, "Send one JSON-RPC request.", 400)
    if "id" not in message:  # a notification: nothing to answer
        return Response(status_code=202)
    id_, method, params = message["id"], message["method"], message.get("params") or {}
    if not isinstance(params, dict):
        return error(id_, -32602, "params must be an object.")

    if method == "initialize":
        asked = params.get("protocolVersion")
        result = {"protocolVersion": asked if asked in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "tomato-ai-platform", "version": "1.0.0"},
                  "instructions": "Read-only questions about spend, budgets, health, failures, prompts and evals of Tomato's LLM platform."}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": name, "description": description, "annotations": {"readOnlyHint": True},
                             "inputSchema": {"type": "object", "properties": properties, "additionalProperties": False}}
                            for name, (_f, description, properties) in TOOLS.items()]}
    elif method == "tools/call":
        if not isinstance(params.get("name"), str) or params["name"] not in TOOLS:
            return error(id_, -32602, f"Unknown tool. Known: {', '.join(TOOLS)}.")
        result = await call_tool(request.app.state, params)
    else:
        return error(id_, -32601, f"Method not found: {method}")
    return JSONResponse({"jsonrpc": "2.0", "id": id_, "result": result})
