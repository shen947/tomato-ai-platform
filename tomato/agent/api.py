"""HTTP side of the refund agent: a page at /agent and a chat endpoint.

Runs inside the platform's web process on the free host, or on its own with
`uvicorn tomato.agent.api:app` (then GATEWAY_URL says where the gateway is).
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import get_settings
from ..controlplane.dashboard import PAGE_HEADERS
from ..controlplane.prompts import PromptRegistry
from ..db import create_pool, run_migrations
from .core import CUSTOMER, MAX_MESSAGE_CHARS, AgentUnavailable, RefundAgent, ensure_prompt

router = APIRouter()
STATIC = Path(__file__).parent.parent / "static"


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: str | None = None
    chaos: str | None = Field(default=None, pattern="^[a-z]{1,20}$", description="Simulate an outage of this provider")
    stream: bool = False


@router.get("/agent", include_in_schema=False)
async def page():
    return FileResponse(STATIC / "agent.html", media_type="text/html", headers=PAGE_HEADERS)


@router.get("/api/agent/orders")
async def orders(request: Request):
    rows = await request.app.state.agent.pool.fetch(
        "SELECT id, restaurant, items, total_inr, status, delivered_minutes_ago, minutes_late, already_refunded_inr "
        "FROM mock_orders WHERE customer = $1 ORDER BY id DESC", CUSTOMER)
    return {"customer": CUSTOMER, "orders": [{**dict(r), "items": json.loads(r["items"])} for r in rows]}


@router.post("/api/agent/chat")
async def chat(request: Request, body: ChatIn):
    """Without `stream` one JSON object with the answer and all steps; with it, one event per step."""
    agent: RefundAgent = request.app.state.agent
    session_id = body.session_id or await agent.open_session()
    steps = agent.reply(session_id, body.message.strip() or body.message, body.chaos)
    if not body.stream:
        try:
            events = [event async for event in steps]
        except AgentUnavailable as e:
            raise HTTPException(503, str(e)) from None
        return {"session_id": session_id, "answer": events[-1]["text"], "steps": events[:-1]}

    async def sse():
        yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
        try:
            async for event in steps:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except AgentUnavailable as e:
            yield f"data: {json.dumps({'type': 'error', 'text': str(e)}, ensure_ascii=False)}\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream", headers={"cache-control": "no-cache"})


def gateway_client(settings) -> httpx.AsyncClient:
    url = settings.gateway_url or f"http://127.0.0.1:{os.environ.get('PORT', '8000')}"
    return httpx.AsyncClient(base_url=url, timeout=60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pool = await create_pool(settings.database_url)
    await run_migrations(pool)
    await ensure_prompt(PromptRegistry(pool))
    async with gateway_client(settings) as gateway:
        app.state.agent = RefundAgent(pool, gateway)
        yield
    await pool.close()


app = FastAPI(title="Tomato refund agent", lifespan=lifespan)
app.include_router(router)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
