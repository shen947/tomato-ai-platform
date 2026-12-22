"""Data plane: the OpenAI-compatible HTTP surface (POST /v1/chat/completions).

Hot path for one request:
  auth (cached key lookup) -> limits (one Redis script) -> route + fallback -> provider call
  -> settle the real usage in Redis -> response/stream back.
Anything slower (ledger rows, traces, analytics) happens OFF this path, in the background.
"""
import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..controlplane.store import AuthContext
from .limits import LimitExceeded, Reservation
from .providers import ProviderError
from .router import AllProvidersFailed, CallerError, RouteResult
from .usage import Usage, estimate_prompt_tokens, parse_usage

log = logging.getLogger(__name__)
router = APIRouter()


def openai_error(status: int, message: str, err_type: str, code: str | None = None,
                 headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, headers=headers,
                        content={"error": {"message": message, "type": err_type, "code": code}})


async def require_key(request: Request, authorization: str | None = Header(default=None)) -> AuthContext:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing API key. Send 'Authorization: Bearer <key>'.")
    ctx = await request.app.state.store.authenticate(authorization[7:].strip())
    if ctx is None:
        raise HTTPException(401, "Invalid API key.")
    return ctx


def parse_chaos(header: str | None) -> set[str]:
    """'X-Tomato-Chaos: fail-provider=groq' (also accepts comma/semicolon separated lists)."""
    failing: set[str] = set()
    if not header:
        return failing
    for part in header.replace(";", ",").split(","):
        part = part.strip()
        if part.startswith("fail-provider="):
            failing.add(part.split("=", 1)[1].strip().lower())
        elif failing and "=" not in part and part:
            failing.add(part.lower())  # "fail-provider=a,b"
    return failing


def route_headers(route: RouteResult) -> dict[str, str]:
    return {
        "x-tomato-provider": route.model.provider,
        "x-tomato-model": route.model.model,
        "x-tomato-fallback": str(route.fallback).lower(),
        "x-tomato-attempts": str(len(route.attempts)),
    }


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, ctx: AuthContext = Depends(require_key),
                           x_tomato_chaos: str | None = Header(default=None)):
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return openai_error(400, "Request body must be JSON.", "invalid_request_error")
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        return openai_error(400, "'messages' must be a non-empty list.", "invalid_request_error")

    state = request.app.state
    chaos = parse_chaos(x_tomato_chaos)
    policy = ctx.team.routing_policy

    # Reserve a rough cost before spending anything; the real numbers replace it afterwards.
    ranked = state.router.candidates(body.get("model"), policy, bool(body.get("tools")))
    est = Usage(estimate_prompt_tokens(body), body.get("max_completion_tokens") or body.get("max_tokens") or 512)
    est_inr = ranked[0].cost_inr(est.prompt_tokens, est.completion_tokens) if ranked else 0.0
    try:
        reservation = await state.limiter.admit(ctx, est.total_tokens, est_inr)
    except LimitExceeded as e:
        headers = {"retry-after": str(e.retry_after)} if e.retry_after else None
        err_type = "insufficient_quota" if e.code == "budget_exceeded" else "rate_limit_error"
        return openai_error(429, e.message, err_type, e.code, headers)
    meter = Meter(state, ctx, reservation, body)

    try:
        if body.get("stream"):
            chunks, route = await state.router.stream(body, policy, chaos)
            meter.streaming = True  # from here on _sse() settles it
            return StreamingResponse(_sse(chunks, route, meter, body), media_type="text/event-stream",
                                     headers={**route_headers(route), **meter.headers(), "cache-control": "no-cache"})
        data, route = await state.router.complete(body, policy, chaos)
        cost = await meter.finish(route, parse_usage(data.get("usage")))
        return JSONResponse(data, headers={**route_headers(route), **meter.headers(), "x-tomato-cost-inr": f"{cost:.8f}"})
    except CallerError as e:
        return openai_error(e.err.status or 400, f"Provider rejected the request: {e.err.message}",
                            "invalid_request_error")
    except AllProvidersFailed as e:
        tried = ", ".join(f"{a.provider}/{a.model}:{a.outcome}" for a in e.attempts) or "none configured"
        return openai_error(503, f"All providers failed ({tried}).", "provider_unavailable", "all_providers_failed")
    finally:
        if not meter.streaming:
            meter.release_if_unused()


class Meter:
    """Turns one reservation into exactly one settled amount, however the request ends."""

    def __init__(self, state, ctx: AuthContext, reservation: Reservation, body: dict):
        self.state, self.ctx, self.reservation, self.body = state, ctx, reservation, body
        self.done = False
        self.streaming = False

    def headers(self) -> dict[str, str]:
        return {"x-request-id": self.reservation.request_id,
                "x-ratelimit-limit-requests": str(self.reservation.rpm_limit),
                "x-ratelimit-remaining-requests": str(self.reservation.rpm_remaining)}

    def _record(self, route: RouteResult, usage: Usage) -> tuple[float, asyncio.Task]:
        self.done = True
        cost = route.model.cost_inr(usage.prompt_tokens, usage.completion_tokens)
        ledger, r = self.state.ledger, self.reservation
        ledger.spawn(ledger.insert(r.request_id, r.team_id, self.ctx.key_id, route.model.provider,
                                   route.model.model, usage, cost))
        return cost, ledger.spawn(self.state.limiter.settle(r, usage.total_tokens, cost))

    async def finish(self, route: RouteResult, usage: Usage | None, output_chars: int = 0) -> float:
        """Waits for Redis, so that the caller's next request already sees this one's spend."""
        cost, settled = self._record(route, usage or self._estimate(output_chars))
        await asyncio.shield(settled)
        return cost

    def finish_in_background(self, route: RouteResult, usage: Usage | None, output_chars: int) -> None:
        """For a client that hung up: we are being cancelled and must not wait for anything."""
        if not self.done:
            self._record(route, usage or self._estimate(output_chars))

    def _estimate(self, output_chars: int) -> Usage:
        return Usage(estimate_prompt_tokens(self.body), output_chars // 4, estimated=True)

    def release_if_unused(self) -> None:
        if not self.done:  # nothing was served, so nothing is owed
            self.done = True
            self.state.ledger.spawn(self.state.limiter.settle(self.reservation, 0, 0.0))


async def _sse(chunks, route: RouteResult, meter: Meter, body: dict):
    """Relays provider chunks as server-sent events and meters them. We always ask providers for
    usage, but like OpenAI we only pass the usage-only chunk on if the client asked for it."""
    wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    usage, output_chars = None, 0
    try:
        try:
            async for chunk in chunks:
                usage = parse_usage(chunk.get("usage")) or usage
                for choice in chunk.get("choices") or []:
                    output_chars += len(json.dumps(choice.get("delta") or {}, ensure_ascii=False))
                if chunk.get("choices") or wants_usage:
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        except ProviderError as e:  # provider died mid-stream: bytes are already out, so report in-band
            log.warning("stream %s interrupted: %s", meter.reservation.request_id, e)
            err = {"error": {"message": "The provider's stream was interrupted.", "type": "provider_error"}}
            yield f"data: {json.dumps(err)}\n\n"
        await meter.finish(route, usage, output_chars)
        yield "data: [DONE]\n\n"
    finally:
        meter.finish_in_background(route, usage, output_chars)


@router.get("/v1/usage")
async def usage(request: Request, ctx: AuthContext = Depends(require_key)):
    """What the calling team has used this month, against its budgets."""
    tokens, inr = await request.app.state.limiter.usage(ctx.team.id)
    return {"team_id": ctx.team.id, "tokens_used": tokens, "token_budget": ctx.team.token_budget,
            "inr_used": round(inr, 8), "budget_inr": ctx.team.budget_inr, "rpm_limit": ctx.team.rpm_limit}


@router.get("/v1/models")
async def list_models(request: Request, ctx: AuthContext = Depends(require_key)):
    catalog = request.app.state.router.catalog
    return {"object": "list",
            "data": [{"id": "auto", "object": "model", "owned_by": "tomato"}] +
                    [{"id": m.qualified_name, "object": "model", "owned_by": m.provider} for m in catalog]}
