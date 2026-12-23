"""Test hooks used by the organisers' automated tests. Names and shapes are fixed by the brief.
Mounted only when ENABLE_EVAL_HOOKS=true."""
from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/eval")


class EvalTeamIn(BaseModel):
    rpm: int | None = None
    budget_inr: float | None = None
    blocked_topics: list[str] | None = None
    # Ours, not in the brief: handy for trying the cache settings.
    cache_threshold: float | None = Field(default=None, ge=0.5, le=1)
    cache_ttl_s: int | None = Field(default=None, ge=1, le=30 * 86400)


@router.post("/team")
async def create_eval_team(request: Request, payload: EvalTeamIn | None = None):
    payload = payload or EvalTeamIn()
    store = request.app.state.store
    team = await store.create_team(
        name="eval-team", rpm_limit=payload.rpm, budget_inr=payload.budget_inr,
        blocked_topics=payload.blocked_topics or [],
        # Cached answers are free, so a budget test that repeats one prompt would never use its
        # budget up. Teams created here with a budget therefore start with the cache off.
        cache_enabled=payload.budget_inr is None,
        cache_threshold=payload.cache_threshold, cache_ttl_s=payload.cache_ttl_s,
    )
    _, raw_key = await store.create_key(team.id)
    return {"api_key": raw_key, "team_id": team.id}


@router.get("/providers")
async def eval_providers(request: Request):
    return {"providers": request.app.state.router.provider_names()}
