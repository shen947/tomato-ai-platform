"""Data plane: the OpenAI-compatible HTTP surface (POST /v1/chat/completions).

Hot path for one request:
  auth (cached key lookup) -> route + fallback -> provider call -> response/stream back.
Anything slower (trace storage, analytics) must happen OFF this path.
"""
import json

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..controlplane.store import AuthContext
from .router import AllProvidersFailed, CallerError, RouteResult

router = APIRouter()


def openai_error(status: int, message: str, err_type: str, code: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type, "code": code}})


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

    gw_router = request.app.state.router
    chaos = parse_chaos(x_tomato_chaos)
    policy = ctx.team.routing_policy

    try:
        if body.get("stream"):
            chunks, route = await gw_router.stream(body, policy, chaos)
            return StreamingResponse(_sse(chunks), media_type="text/event-stream",
                                     headers={**route_headers(route), "cache-control": "no-cache"})
        data, route = await gw_router.complete(body, policy, chaos)
        return JSONResponse(data, headers=route_headers(route))
    except CallerError as e:
        return openai_error(e.err.status or 400, f"Provider rejected the request: {e.err.message}",
                            "invalid_request_error")
    except AllProvidersFailed as e:
        tried = ", ".join(f"{a.provider}/{a.model}:{a.outcome}" for a in e.attempts) or "none configured"
        return openai_error(503, f"All providers failed ({tried}).", "provider_unavailable", "all_providers_failed")


async def _sse(chunks):
    try:
        async for chunk in chunks:
            yield f"data: {json.dumps(chunk)}\n\n"
    except Exception as e:  # provider died mid-stream: we already sent bytes, so report in-band
        err = {"error": {"message": f"stream interrupted: {e}", "type": "provider_error"}}
        yield f"data: {json.dumps(err)}\n\n"
    yield "data: [DONE]\n\n"


@router.get("/v1/models")
async def list_models(request: Request, ctx: AuthContext = Depends(require_key)):
    catalog = request.app.state.router.catalog
    return {"object": "list",
            "data": [{"id": "auto", "object": "model", "owned_by": "tomato"}] +
                    [{"id": m.qualified_name, "object": "model", "owned_by": m.provider} for m in catalog]}
