"""App factory. In production one process hosts the gateway (data plane) and the control
plane; they share nothing but Postgres/Redis, so they can be split into separate services
by mounting different routers (see ARCHITECTURE.md)."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from redis.asyncio import Redis

from .agent import api as agent_api
from .agent.core import RefundAgent, ensure_prompt
from .config import Settings, get_settings
from .controlplane import admin, dashboard, eval_hooks, mcp
from .controlplane.prompts import PromptError, PromptRegistry
from .controlplane.store import ControlPlaneStore
from .db import create_pool, run_migrations
from .gateway import api as gateway_api
from .gateway.cache import Embedder, SemanticCache
from .gateway.guardrails import TopicGuard, install_log_redaction
from .gateway.limits import Limiter
from .gateway.providers import build_providers
from .gateway.router import Router
from .gateway.shadow import Shadow
from .gateway.tracing import Tracer
from .gateway.usage import Ledger
from .keepalive import keep_awake
from .seed import seed_demo


def create_app(settings: Settings | None = None, transport=None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        install_log_redaction()
        pool = await create_pool(settings.database_url)
        await run_migrations(pool)
        redis = Redis.from_url(settings.redis_url, socket_timeout=1, socket_connect_timeout=1)
        providers = build_providers(settings, transport)
        app.state.settings = settings
        app.state.store = ControlPlaneStore(pool, settings.key_cache_ttl_s)
        app.state.router = Router(providers, settings)
        app.state.topic_guard = TopicGuard(app.state.router)
        app.state.embedder = Embedder(providers, settings.embedding_timeout_s)
        app.state.cache = SemanticCache(pool, app.state.embedder, app.state.router, settings)
        app.state.ledger = Ledger(pool)
        app.state.limiter = Limiter(redis, app.state.ledger, settings.default_rpm)
        app.state.shadow = Shadow(pool, app.state.router, app.state.embedder, app.state.ledger)
        app.state.tracer = Tracer(redis, app.state.ledger.spawn)
        app.state.prompts = PromptRegistry(pool)
        app.state.sessions = admin.Sessions(settings)
        app.state.metrics_cache = {}
        await ensure_prompt(app.state.prompts)
        agent_gateway = agent_api.gateway_client(settings)
        app.state.agent = RefundAgent(pool, agent_gateway)
        if settings.seed_demo:
            await seed_demo(pool, redis, app.state.prompts)
        pinger = asyncio.create_task(keep_awake(settings.render_external_url)) if settings.render_external_url else None
        yield
        if pinger:
            pinger.cancel()
        await app.state.ledger.drain()  # finish background writes before closing connections
        await agent_gateway.aclose()
        for p in providers.values():
            await p.aclose()
        await redis.aclose()
        await pool.close()

    app = FastAPI(title="Tomato AI Platform", lifespan=lifespan)
    app.include_router(gateway_api.router)
    app.include_router(dashboard.router)
    app.include_router(admin.router)
    app.include_router(mcp.router)
    app.include_router(agent_api.router)
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

    @app.exception_handler(PromptError)
    async def show_prompt_error(_: Request, e: PromptError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    if settings.enable_eval_hooks:
        app.include_router(eval_hooks.router)

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/dashboard")

    @app.get("/health")
    async def health(request: Request):
        r = request.app.state.router
        return {"status": "ok", "providers": {
            n: {**b.snapshot(), "quota": getattr(r.providers[n], "quota", {})} for n, b in r.breakers.items()}}

    return app


app = create_app()
