"""Data plane: the OpenAI-compatible HTTP surface (POST /v1/chat/completions).

Hot path for one request:
  auth (cached key lookup) -> PII redaction -> limits (one Redis script) -> blocked topics
  -> semantic cache -> route + fallback -> provider call -> JSON-schema check -> settle the real usage in Redis
  -> response/stream back.
Anything slower (ledger rows, storing cache entries, traces) happens OFF this path, in the background.
"""
import asyncio
import json
import logging
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..controlplane.prompts import PromptError, apply_prompt
from ..controlplane.store import AuthContext
from .cache import EMBEDDING_MODEL, Lookup, cacheable_answer
from .guardrails import OutputSchema, message_text, redact_body, user_text
from .limits import LimitExceeded, Reservation, new_request_id
from .providers import ProviderError
from .router import AllProvidersFailed, CallerError, RouteResult
from .shadow import Primary
from .tracing import Trace
from .usage import Usage, estimate_prompt_tokens, parse_usage

log = logging.getLogger(__name__)
router = APIRouter()


def openai_error(status: int, message: str, err_type: str, code: str | None = None,
                 headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, headers=headers,
                        content={"error": {"message": message, "type": err_type, "code": code}})


async def require_key(request: Request, authorization: str | None = Header(default=None)) -> AuthContext:
    request.state.started = time.perf_counter()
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
                           x_tomato_chaos: str | None = Header(default=None),
                           x_tomato_cache: str | None = Header(default=None),
                           x_tomato_fallback: str | None = Header(default=None),
                           x_tomato_session: str | None = Header(default=None)):
    state = request.app.state
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return openai_error(400, "Request body must be JSON.", "invalid_request_error")
    if not isinstance(body, dict) or not isinstance(body.get("messages") or [], list):
        return openai_error(400, "'messages' must be a list.", "invalid_request_error")
    try:
        prompt = await apply_prompt(state.prompts, body)
    except PromptError as e:
        return openai_error(400, str(e), "invalid_request_error", "invalid_prompt")
    if not body.get("messages"):
        return openai_error(400, "'messages' must be a non-empty list.", "invalid_request_error")

    pinned = (x_tomato_fallback or "").strip().lower() == "off"
    if pinned and state.router.find_model(body.get("model")) is None:
        return openai_error(400, "X-Tomato-Fallback: off needs a model that the gateway knows.", "invalid_request_error")

    try:
        schema = OutputSchema.from_request(body)
    except ValueError as e:
        return openai_error(400, str(e), "invalid_request_error", "invalid_json_schema")

    body, redacted = redact_body(body)  # from here on nobody sees the original text
    trace = Trace(ctx.team.id, ctx.key_id, ctx.team.routing_policy, body.get("model"), bool(body.get("stream")),
                  request.state.started, redacted=redacted, input_preview=user_text(body["messages"]),
                  prompt=prompt and prompt.label, session=x_tomato_session and x_tomato_session[:64])
    try:
        response = await _serve(state, ctx, body, schema, redacted, parse_chaos(x_tomato_chaos), x_tomato_cache,
                                pinned, trace)
        trace.status = response.status_code
        if prompt:
            response.headers["x-tomato-prompt"] = prompt.label
        return response
    except asyncio.CancelledError:
        trace.client_gone = True
        raise
    except Exception:
        trace.status, trace.error_code = 500, "internal_error"
        raise
    finally:
        if not trace.handed_over:
            state.tracer.emit(trace)


async def _serve(state, ctx: AuthContext, body: dict, schema: OutputSchema | None, redacted: dict, chaos: set[str],
                 cache_header: str | None, pinned: bool, trace: Trace):
    policy = ctx.team.routing_policy

    def fail(status: int, message: str, err_type: str, code: str | None = None, headers: dict | None = None):
        trace.error_code = code or err_type
        return openai_error(status, message, err_type, code, headers)

    # Reserve a rough cost before spending anything; the real numbers replace it afterwards.
    ranked = state.router.candidates(body.get("model"), policy, bool(body.get("tools")))
    est = Usage(estimate_prompt_tokens(body), body.get("max_completion_tokens") or body.get("max_tokens") or 512)
    est_inr = ranked[0].cost_inr(est.prompt_tokens, est.completion_tokens) if ranked else 0.0
    try:
        reservation = await state.limiter.admit(ctx, est.total_tokens, est_inr)
    except LimitExceeded as e:
        trace.request_id = new_request_id()
        headers = {"x-request-id": trace.request_id} | ({"retry-after": str(e.retry_after)} if e.retry_after else {})
        err_type = "insufficient_quota" if e.code == "budget_exceeded" else "rate_limit_error"
        return fail(429, e.message, err_type, e.code, headers)
    trace.request_id = reservation.request_id
    meter = Meter(state, ctx, reservation, body, trace)
    meter.may_shadow = not chaos and not pinned  # neither outage tests nor evals
    meter.schema = schema

    try:
        started = time.perf_counter()
        topic, decided_by = await state.topic_guard.check(
            body["messages"], ctx.team.blocked_topics, chaos, meter.record_guardrail)
        trace.topic_check, trace.topic_check_ms = decided_by, (time.perf_counter() - started) * 1000
        extra = {**meter.headers(), "x-tomato-topic-check": decided_by}
        if redacted:
            extra["x-tomato-redacted"] = ",".join(f"{kind}={n}" for kind, n in redacted.items())
        if topic:
            return fail(400, f"This request was blocked: the topic '{topic}' is not allowed for your team.",
                        "policy_violation", "blocked_topic", extra)

        found = await state.cache.lookup(ctx.team, body, redacted, chaos, cache_header,
                                         meter.record_embedding, meter.record_judge)
        trace.cache, trace.cache_similarity, trace.cache_rejected_by = found.status, found.similarity, found.rejected_by
        trace.embed_ms, trace.judge_ms = found.embed_ms, found.judge_ms
        extra["x-tomato-cache"] = found.status
        if found.similarity is not None:
            extra["x-tomato-cache-similarity"] = f"{found.similarity:.4f}"
        if found.rejected_by:
            extra["x-tomato-cache-rejected"] = found.rejected_by
        if found.answer:  # costs nothing: the reservation is released below
            model_name = str(found.answer.get("model"))
            trace.model, trace.output_preview = model_name, message_text(found.answer)
            if (model := state.router.find_model(model_name)) and (once := parse_usage(found.answer.get("usage"))):
                trace.saved_inr = model.cost_inr(once.prompt_tokens, once.completion_tokens)
            extra |= {"x-tomato-provider": "cache", "x-tomato-model": model_name, "x-tomato-cost-inr": "0"}
            if body.get("stream"):
                return StreamingResponse(_replay(found.answer, body), media_type="text/event-stream", headers=extra)
            return JSONResponse(found.answer, headers=extra)

        if body.get("stream") and schema is None:
            chunks, route = await _timed(trace, state.router.stream(body, policy, chaos, pinned))
            trace.first_byte_ms = trace.elapsed_ms()
            meter.streaming = trace.handed_over = True  # from here on _sse() settles and traces it
            return StreamingResponse(_sse(chunks, route, meter, body, found), media_type="text/event-stream",
                                     headers={**route_headers(route), **extra, "cache-control": "no-cache"})

        data, route = await _timed(trace, state.router.complete(body, policy, chaos, pinned))
        if schema and (errors := schema.check(data)):
            data, route, errors = await _repair(state, body, policy, chaos, pinned, meter, schema, data, route, errors)
            trace.schema_repaired = not errors
            extra["x-tomato-schema-repaired"] = str(not errors).lower()
            if errors:
                await meter.finish(route, parse_usage(data.get("usage")))  # the tokens were still used
                return fail(502, "The model's reply did not match the JSON schema, even after one repair: "
                            + "; ".join(errors), "invalid_model_output", "schema_validation_failed", extra)
        cost = await meter.finish(route, parse_usage(data.get("usage")))
        trace.output_preview = message_text(data)
        meter.add_to_response(data)
        meter.remember(found, data)
        meter.shadow(route, data["choices"][0]["message"], trace.model_ms)
        extra = {**route_headers(route), **extra, "x-tomato-cost-inr": f"{cost:.8f}"}
        if body.get("stream"):  # JSON must be checked as a whole, so it is streamed after the fact
            return StreamingResponse(_replay(data, body), media_type="text/event-stream", headers=extra)
        return JSONResponse(data, headers=extra)
    except CallerError as e:
        return fail(e.err.status or 400, f"Provider rejected the request: {e.err.message}", "invalid_request_error")
    except AllProvidersFailed as e:
        tried = ", ".join(map(str, e.attempts)) or "none configured"
        return fail(503, f"All providers failed ({tried}).", "provider_unavailable", "all_providers_failed")
    finally:
        if not meter.streaming:
            meter.release_if_unused()


async def _timed(trace: Trace, call):
    """Runs a router call and notes what it did, also when it fails."""
    started = time.perf_counter()
    try:
        result, route = await call
        trace.attempts += route.attempts
        trace.fallback = trace.fallback or route.fallback
        return result, route
    except (AllProvidersFailed, CallerError) as e:
        trace.attempts += e.attempts
        raise
    finally:
        trace.model_ms += (time.perf_counter() - started) * 1000


async def _repair(state, body, policy, chaos, pinned, meter, schema, data, route, errors):
    """One automatic retry that shows the model its own reply and what is wrong with it."""
    meter.add_call(route, parse_usage(data.get("usage")))
    data, route = await _timed(
        meter.trace, state.router.complete(schema.repair_request(body, data, errors), policy, chaos, pinned))
    return data, route, schema.check(data)


class Meter:
    """Turns one reservation into exactly one settled amount, however the request ends."""

    def __init__(self, state, ctx: AuthContext, reservation: Reservation, body: dict, trace: Trace | None = None):
        self.state, self.ctx, self.reservation, self.body = state, ctx, reservation, body
        self.trace = trace
        self.may_shadow, self.schema = False, None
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
        self._record_platform_call(route, usage, "guardrail")

    def record_judge(self, route: RouteResult, usage: Usage) -> None:
        self._record_platform_call(route, usage, "cache_judge")

    def _record_platform_call(self, route: RouteResult, usage: Usage, kind: str) -> None:
        """Topic checks and cache judgements are the platform's cost: visible in the ledger, but
        not charged to the team's budget."""
        ledger, r = self.state.ledger, self.reservation
        ledger.spawn(ledger.insert(
            f"{r.request_id}_{kind}", r.team_id, self.ctx.key_id, route.model.provider, route.model.model,
            usage, route.model.cost_inr(usage.prompt_tokens, usage.completion_tokens), kind=kind))

    def record_embedding(self, tokens: int) -> None:
        """Platform cost as well: the team pays for answers, not for our cache lookups."""
        ledger, r = self.state.ledger, self.reservation
        ledger.spawn(ledger.insert(r.request_id + "_embed", r.team_id, self.ctx.key_id, EMBEDDING_MODEL.provider,
                                   EMBEDDING_MODEL.model, Usage(tokens, 0), EMBEDDING_MODEL.cost_inr(tokens, 0),
                                   kind="embedding"))

    def remember(self, found: Lookup, data: dict) -> None:
        if found.storable and (answer := cacheable_answer(data)):
            self.state.ledger.spawn(self.state.cache.store(self.ctx.team, found, answer))

    def shadow(self, route: RouteResult, message: dict, ms: float) -> None:
        if self.may_shadow:
            self.state.shadow.maybe(self.ctx.team, self.body, self.schema, Primary(
                self.reservation.request_id, self.ctx.key_id, route.model.qualified_name, message, ms, self.trace.cost_inr))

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
        if self.trace:
            self.trace.provider, self.trace.model = route.model.provider, route.model.model
            self.trace.usage, self.trace.cost_inr = usage, cost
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


async def _sse(chunks, route: RouteResult, meter: Meter, body: dict, found: Lookup):
    """Relays provider chunks as server-sent events and meters them. We always ask providers for
    usage, but like OpenAI we only pass the usage-only chunk on if the client asked for it."""
    wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    usage, output_chars = None, 0
    text, finish_reason, last = [], None, {}  # collected for the cache
    completed, tool_deltas = False, []
    try:
        try:
            async for chunk in chunks:
                usage = parse_usage(chunk.get("usage")) or usage
                last = chunk if chunk.get("choices") else last
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text.append(delta.get("content") or "")
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if delta.get("tool_calls"):
                        tool_deltas += delta["tool_calls"]
                        finish_reason = "tool_calls"
                    output_chars += len(json.dumps(choice.get("delta") or {}, ensure_ascii=False))
                if chunk.get("choices") or wants_usage:
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        except ProviderError as e:  # provider died mid-stream: bytes are already out, so report in-band
            log.warning("stream %s interrupted: %s", meter.reservation.request_id, e)
            err = {"error": {"message": "The provider's stream was interrupted.", "type": "provider_error"}}
            yield f"data: {json.dumps(err)}\n\n"
            finish_reason, meter.trace.error_code = "error", "stream_interrupted"
        await meter.finish(route, usage, output_chars)
        meter.remember(found, {
            "id": last.get("id"), "created": last.get("created"), "model": last.get("model"),
            "choices": [{"message": {"content": "".join(text)}, "finish_reason": finish_reason}],
            "usage": usage and {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                                "total_tokens": usage.total_tokens}})
        if finish_reason != "error":
            before_model = meter.trace.first_byte_ms - meter.trace.model_ms
            meter.shadow(route, {"content": "".join(text), "tool_calls": merge_tool_calls(tool_deltas)},
                         meter.trace.elapsed_ms() - before_model)
        completed = True
        yield "data: [DONE]\n\n"
    finally:
        meter.finish_in_background(route, usage, output_chars)
        meter.trace.client_gone = not completed
        meter.trace.output_preview = "".join(text)
        meter.state.tracer.emit(meter.trace)


def merge_tool_calls(deltas: list[dict]) -> list[dict]:
    """Streamed tool calls arrive in pieces: the name first, then parts of the arguments."""
    calls: dict[int, dict] = {}
    for d in deltas:
        call = calls.setdefault(d.get("index") or 0, {"function": {"name": "", "arguments": ""}})
        part = d.get("function") or {}
        call["function"]["name"] += part.get("name") or ""
        call["function"]["arguments"] += part.get("arguments") or ""
    return [calls[i] for i in sorted(calls)]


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


@router.post("/v1/embeddings")
async def embeddings(request: Request, ctx: AuthContext = Depends(require_key)):
    """OpenAI-compatible embeddings, with the same redaction, limits and metering as chat."""
    state = request.app.state
    try:
        body = await request.json()
        texts = [body["input"]] if isinstance(body["input"], str) else body["input"]
        if not 1 <= len(texts) <= 100 or not all(isinstance(t, str) and t for t in texts):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return openai_error(400, "'input' must be a text or a list of 1 to 100 texts.", "invalid_request_error")
    clean, _ = redact_body({"messages": texts})
    est = sum(len(t) for t in texts) // 4 + 1
    try:
        reservation = await state.limiter.admit(ctx, est, EMBEDDING_MODEL.cost_inr(est, 0))
    except LimitExceeded as e:
        return openai_error(429, e.message, "rate_limit_error", e.code,
                            {"retry-after": str(e.retry_after)} if e.retry_after else None)
    meter = Meter(state, ctx, reservation, body)
    try:
        vectors, tokens = await state.embedder.embed(clean["messages"])
        await meter.finish(RouteResult(EMBEDDING_MODEL, EMBEDDING_MODEL), Usage(tokens, 0))
    except ProviderError as e:
        return openai_error(503, f"Embeddings are unavailable: {e.message[:200]}", "provider_unavailable")
    finally:
        meter.release_if_unused()
    return JSONResponse({"object": "list", "model": EMBEDDING_MODEL.model,
                         "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
                         "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}, headers=meter.headers())


@router.delete("/v1/cache")
async def clear_cache(request: Request, ctx: AuthContext = Depends(require_key)):
    """Empties the calling team's cache, for example after a prompt change or a bad answer."""
    return {"deleted": await request.app.state.cache.clear(ctx.team.id)}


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
