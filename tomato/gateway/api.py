"""Data plane: the OpenAI-compatible HTTP surface (POST /v1/chat/completions).

Hot path for one request:
  auth (cached key lookup) -> PII redaction -> limits (one Redis script) -> blocked topics
  -> route + fallback -> provider call -> JSON-schema check -> settle the real usage in Redis
  -> response/stream back.
Anything slower (ledger rows, traces, analytics) happens OFF this path, in the background.
"""
import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..controlplane.store import AuthContext
from .guardrails import OutputSchema, redact_body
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
        "x-tomato-route": ", ".join(map(str, route.attempts)),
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

    try:
        schema = OutputSchema.from_request(body)
    except ValueError as e:
        return openai_error(400, str(e), "invalid_request_error", "invalid_json_schema")

    body, redacted = redact_body(body)  # from here on nobody sees the original text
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
        topic, decided_by = await state.topic_guard.check(
            body["messages"], ctx.team.blocked_topics, chaos, meter.record_guardrail)
        extra = {**meter.headers(), "x-tomato-topic-check": decided_by}
        if redacted:
            extra["x-tomato-redacted"] = ",".join(f"{kind}={n}" for kind, n in redacted.items())
        if topic:
            return openai_error(400, f"This request was blocked: the topic '{topic}' is not allowed for your team.",
                                "policy_violation", "blocked_topic", extra)

        if body.get("stream") and schema is None:
            chunks, route = await state.router.stream(body, policy, chaos)
            meter.streaming = True  # from here on _sse() settles it
            return StreamingResponse(_sse(chunks, route, meter, body), media_type="text/event-stream",
                                     headers={**route_headers(route), **extra, "cache-control": "no-cache"})

        data, route = await state.router.complete(body, policy, chaos)
        if schema and (errors := schema.check(data)):
            data, route, errors = await _repair(state, body, policy, chaos, meter, schema, data, route, errors)
            extra["x-tomato-schema-repaired"] = str(not errors).lower()
            if errors:
                await meter.finish(route, parse_usage(data.get("usage")))  # the tokens were still used
                return openai_error(502, "The model's reply did not match the JSON schema, even after one repair: "
                                    + "; ".join(errors), "invalid_model_output", "schema_validation_failed", extra)
        cost = await meter.finish(route, parse_usage(data.get("usage")))
        meter.add_to_response(data)
        extra = {**route_headers(route), **extra, "x-tomato-cost-inr": f"{cost:.8f}"}
        if body.get("stream"):  # JSON must be checked as a whole, so it is streamed after the fact
            return StreamingResponse(_replay(data, body), media_type="text/event-stream", headers=extra)
        return JSONResponse(data, headers=extra)
    except CallerError as e:
        return openai_error(e.err.status or 400, f"Provider rejected the request: {e.err.message}",
                            "invalid_request_error")
    except AllProvidersFailed as e:
        tried = ", ".join(map(str, e.attempts)) or "none configured"
        return openai_error(503, f"All providers failed ({tried}).", "provider_unavailable", "all_providers_failed")
    finally:
        if not meter.streaming:
            meter.release_if_unused()


async def _repair(state, body, policy, chaos, meter, schema, data, route, errors):
    """One automatic retry that shows the model its own reply and what is wrong with it."""
    meter.add_call(route, parse_usage(data.get("usage")))
    data, route = await state.router.complete(schema.repair_request(body, data, errors), policy, chaos)
    return data, route, schema.check(data)


class Meter:
    """Turns one reservation into exactly one settled amount, however the request ends."""

    def __init__(self, state, ctx: AuthContext, reservation: Reservation, body: dict):
        self.state, self.ctx, self.reservation, self.body = state, ctx, reservation, body
        self.done = False
        self.streaming = False
        self.earlier_usage, self.earlier_cost = Usage(), 0.0  # a first reply that needed repair

    def headers(self) -> dict[str, str]:
        return {"x-request-id": self.reservation.request_id,
                "x-ratelimit-limit-requests": str(self.reservation.rpm_limit),
                "x-ratelimit-remaining-requests": str(self.reservation.rpm_remaining)}

    def add_call(self, route: RouteResult, usage: Usage | None) -> None:
        usage = usage or self._estimate(0)
        self.earlier_usage += usage
        self.earlier_cost += route.model.cost_inr(usage.prompt_tokens, usage.completion_tokens)

    def record_guardrail(self, route: RouteResult, usage: Usage) -> None:
        """The topic check is the platform's cost: visible in the ledger, not in the budget."""
        ledger, r = self.state.ledger, self.reservation
        ledger.spawn(ledger.insert(
            r.request_id + "_guard", r.team_id, self.ctx.key_id, route.model.provider, route.model.model,
            usage, route.model.cost_inr(usage.prompt_tokens, usage.completion_tokens), kind="guardrail"))

    def add_to_response(self, data: dict) -> None:
        """After a repair the caller pays for two calls, so `usage` must show both."""
        if self.earlier_usage.total_tokens:
            total = self.earlier_usage + (parse_usage(data.get("usage")) or Usage())
            data["usage"] = {"prompt_tokens": total.prompt_tokens, "completion_tokens": total.completion_tokens,
                             "total_tokens": total.total_tokens}

    def _record(self, route: RouteResult, usage: Usage) -> tuple[float, asyncio.Task]:
        self.done = True
        cost = self.earlier_cost + route.model.cost_inr(usage.prompt_tokens, usage.completion_tokens)
        usage = self.earlier_usage + usage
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
        if not self.done:  # nothing was served, so only a failed repair can owe anything
            self.done = True
            self.state.ledger.spawn(self.state.limiter.settle(
                self.reservation, self.earlier_usage.total_tokens, self.earlier_cost))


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


async def _replay(data: dict, body: dict):
    """A finished reply in streaming format, for clients that asked for both JSON and stream."""
    base = {"id": data.get("id"), "object": "chat.completion.chunk", "created": data.get("created"),
            "model": data.get("model")}
    message, finish = data["choices"][0]["message"], data["choices"][0].get("finish_reason")
    delta = {k: v for k, v in message.items() if k in ("role", "content", "tool_calls") and v is not None}
    if "tool_calls" in delta:
        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(delta["tool_calls"])]
    chunks = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
              {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
    if (body.get("stream_options") or {}).get("include_usage"):
        chunks.append({**base, "choices": [], "usage": data.get("usage")})
    for chunk in chunks:
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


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
