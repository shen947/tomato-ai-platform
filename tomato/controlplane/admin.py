"""Control-plane API behind the admin UI (/admin). Three roles:

  viewer  anyone, if PUBLIC_DASHBOARD=true: may look, may not change anything
  judge   one click, if JUDGE_ACCESS=true: may create teams, prompts, datasets and evals, and change
          the teams that a judge created - not anyone else's, and not protected prompts
  admin   signs in with ADMIN_TOKEN: everything

Every change is written to the audit log together with the role that made it.
"""
import hashlib
import hmac
import json
import secrets
import time
from collections import deque
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

from ..gateway.shadow import report
from ..gateway.usage import month_start
from .evals import SCORERS, create_dataset, create_run, summarise
from .prompts import PromptError, find_variables
from .store import VALID_POLICIES

router = APIRouter()
api = APIRouter(prefix="/admin/api")
PAGE = Path(__file__).parent.parent / "static" / "admin.html"
COOKIE = "tomato_session"
SESSION_S = 12 * 3600
JUDGE_RUNS_PER_DAY = 3
JUDGE_CALLS_PER_RUN = 40  # free quotas are 100 calls a day per model


# ------------------------------------------------------------------ sessions
class Sessions:
    """Signed cookies ("role.expiry.signature"), so there is no session store to keep."""

    def __init__(self, settings):
        deployed = bool(settings.render_external_url)
        self.admin_token = settings.admin_token
        # The default token is public knowledge: fine on a laptop, useless on the internet.
        self.admin_enabled = bool(self.admin_token) and not (deployed and self.admin_token == "change-me")
        secret = "session:" + self.admin_token if self.admin_enabled else secrets.token_hex(32)
        self._key = hashlib.sha256(secret.encode()).digest()
        self.secure = deployed
        self._failures: deque[float] = deque()

    def _sign(self, payload: str) -> str:
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()

    def set_cookie(self, response: Response, role: str) -> None:
        payload = f"{role}.{int(time.time()) + SESSION_S}"
        response.set_cookie(COOKIE, f"{payload}.{self._sign(payload)}", max_age=SESSION_S, httponly=True,
                            samesite="strict", secure=self.secure, path="/")

    def role_of(self, cookie: str | None) -> str | None:
        role, _, rest = (cookie or "").partition(".")
        expiry, _, signature = rest.partition(".")
        if not hmac.compare_digest(signature.encode(), self._sign(f"{role}.{expiry}").encode()):
            return None
        return role if int(expiry) > time.time() else None

    def check_admin_token(self, token: str) -> bool:
        now = time.monotonic()
        while self._failures and now - self._failures[0] > 60:
            self._failures.popleft()
        if len(self._failures) >= 10:
            raise HTTPException(429, "Too many wrong tokens. Try again in a minute.")
        if self.admin_enabled and hmac.compare_digest(token.encode(), self.admin_token.encode()):
            return True
        self._failures.append(now)
        return False


def current_role(request: Request) -> str | None:
    settings = request.app.state.settings
    role = request.app.state.sessions.role_of(request.cookies.get(COOKIE))
    if role == "admin" or (role == "judge" and settings.judge_access):
        return role
    return "viewer" if settings.public_dashboard else None


def may_look(role: str | None = Depends(current_role)) -> str:
    if role is None:
        raise HTTPException(401, "Please sign in.")
    return role


def may_change(request: Request, role: str = Depends(may_look)) -> str:
    # SameSite=Strict already keeps other sites from sending the cookie. A custom header is a
    # second lock: a cross-site form cannot set one.
    if request.headers.get("x-requested-with") != "tomato":
        raise HTTPException(400, "Missing header X-Requested-With: tomato.")
    if role == "viewer":
        raise HTTPException(403, "You can look around, but changes need a sign-in.")
    return role


async def audit(db, actor: str, action: str, target: str, **detail) -> None:
    await db.execute("INSERT INTO audit_log (actor, action, target, detail) VALUES ($1, $2, $3, $4::jsonb)",
                     actor, action, target, json.dumps(detail, ensure_ascii=False, default=str))


@router.get("/admin", include_in_schema=False)
async def page():
    from .dashboard import PAGE_HEADERS
    return FileResponse(PAGE, media_type="text/html", headers=PAGE_HEADERS)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginIn(Strict):
    token: str


@api.get("/session")
async def session(request: Request, role: str | None = Depends(current_role)):
    return {"role": role, "judge_access": request.app.state.settings.judge_access}


@api.post("/login")
async def login(request: Request, response: Response, body: LoginIn):
    if not request.app.state.sessions.check_admin_token(body.token.strip()):
        raise HTTPException(401, "That token is not right.")
    request.app.state.sessions.set_cookie(response, "admin")
    return {"role": "admin"}


@api.post("/judge")
async def enter_as_judge(request: Request, response: Response):
    if not request.app.state.settings.judge_access:
        raise HTTPException(403, "Judge access is switched off.")
    request.app.state.sessions.set_cookie(response, "judge")
    return {"role": "judge"}


@api.post("/logout")
async def logout(response: Response):
    response.delete_cookie(COOKIE, path="/")
    return {"role": None}


# ------------------------------------------------------------------ teams and keys
class TeamIn(Strict):
    name: str = Field(min_length=1, max_length=80)
    routing_policy: str = "cheapest"
    rpm_limit: int | None = Field(default=None, ge=0, le=100_000)
    budget_inr: float | None = Field(default=None, ge=0, le=10_000_000)
    token_budget: int | None = Field(default=None, ge=0, le=10**15)
    blocked_topics: list[str] = Field(default=[], max_length=20)
    cache_enabled: bool = True
    cache_threshold: float | None = Field(default=None, ge=0.5, le=1)
    cache_ttl_s: int | None = Field(default=None, ge=1, le=30 * 86400)
    shadow_model: str | None = None
    shadow_percent: int = Field(default=100, ge=1, le=100)

    def clean(self) -> dict:
        """Only the fields that were sent, ready for the database."""
        values = self.model_dump(exclude_unset=True)
        if values.get("routing_policy", "cheapest") not in VALID_POLICIES:
            raise HTTPException(400, f"routing_policy must be one of: {', '.join(sorted(VALID_POLICIES))}.")
        for required in ("name", "routing_policy", "blocked_topics", "cache_enabled"):
            if required in values and values[required] is None:
                raise HTTPException(400, f"{required} cannot be empty.")
        if "blocked_topics" in values:
            values["blocked_topics"] = [t.strip()[:60] for t in values["blocked_topics"] if t.strip()]
        return values


class TeamPatch(TeamIn):
    name: str = Field(default="", min_length=1, max_length=80)


def _known_shadow_model(request: Request, values: dict) -> None:
    if values.get("shadow_model") and request.app.state.router.find_model(values["shadow_model"]) is None:
        raise HTTPException(400, f"Unknown shadow model: {values['shadow_model']}.")


async def _team_for_change(request: Request, team_id: str, role: str):
    team = await request.app.state.store.pool.fetchrow("SELECT * FROM teams WHERE id = $1", team_id)
    if team is None:
        raise HTTPException(404, "There is no such team.")
    if role == "judge" and team["created_by"] != "judge":
        raise HTTPException(403, "Judges can only change teams that a judge created. Create one to try this.")
    return team


@api.get("/teams")
async def list_teams(request: Request, _: str = Depends(may_look)):
    rows = await request.app.state.store.pool.fetch(
        """SELECT t.id, t.name, t.routing_policy, t.rpm_limit, t.budget_inr::float8, t.token_budget, t.blocked_topics,
                  t.cache_enabled, t.cache_threshold, t.cache_ttl_s, t.shadow_model, t.shadow_percent, t.is_system, t.created_by, t.created_at,
                  u.tokens, u.inr AS spent_inr,
                  (SELECT COALESCE(json_agg(json_build_object('id', k.id, 'prefix', k.key_prefix, 'created_at', k.created_at)
                          ORDER BY k.created_at), '[]') FROM api_keys k WHERE k.team_id = t.id AND NOT k.revoked) AS keys
           FROM teams t CROSS JOIN LATERAL (
               SELECT COALESCE(sum(prompt_tokens + completion_tokens), 0)::bigint AS tokens,
                      COALESCE(sum(cost_inr), 0)::float8 AS inr
               FROM usage_ledger WHERE team_id = t.id AND kind = 'chat' AND created_at >= $1) u
           ORDER BY (t.created_by = 'eval-hook'), t.created_at DESC LIMIT 200""", month_start())
    defaults = request.app.state.settings
    return {"teams": [{**dict(r), "keys": json.loads(r["keys"])} for r in rows],
            "models": [m.qualified_name for m in request.app.state.router.catalog],
            "defaults": {"rpm_limit": defaults.default_rpm, "cache_threshold": defaults.cache_threshold,
                         "cache_ttl_s": defaults.cache_ttl_s}}


@api.post("/teams", status_code=201)
async def create_team(request: Request, body: TeamIn, role: str = Depends(may_change)):
    store = request.app.state.store
    values = body.clean()
    _known_shadow_model(request, values)
    team = await store.create_team(**values, created_by=role)
    _, raw_key = await store.create_key(team.id)
    await audit(store.pool, role, "created team", team.id, **values)
    return {"id": team.id, "api_key": raw_key}


@api.patch("/teams/{team_id}")
async def change_team(request: Request, team_id: str, body: TeamPatch, role: str = Depends(may_change)):
    before = await _team_for_change(request, team_id, role)
    values = body.clean()
    _known_shadow_model(request, values)
    if values:
        store = request.app.state.store
        # Column names come from the fixed fields of TeamPatch, never from the request.
        assignments = ", ".join(f"{column} = ${i}" for i, column in enumerate(values, 2))
        await store.pool.execute(f"UPDATE teams SET {assignments} WHERE id = $1", team_id, *values.values())
        store.invalidate_cache()  # applies to the next request, not after the cache expires
        await audit(store.pool, role, "changed team", team_id,
                    **{k: {"from": before[k], "to": v} for k, v in values.items() if before[k] != v})
    return {"ok": True}


@api.post("/teams/{team_id}/keys", status_code=201)
async def create_key(request: Request, team_id: str, role: str = Depends(may_change)):
    await _team_for_change(request, team_id, role)
    store = request.app.state.store
    key_id, raw_key = await store.create_key(team_id)
    await audit(store.pool, role, "created key", team_id, key=key_id)
    return {"id": key_id, "api_key": raw_key}


@api.delete("/teams/{team_id}/keys/{key_id}")
async def revoke_key(request: Request, team_id: str, key_id: str, role: str = Depends(may_change)):
    await _team_for_change(request, team_id, role)
    store = request.app.state.store
    if not await store.pool.fetchval(
            "UPDATE api_keys SET revoked = TRUE WHERE id = $1 AND team_id = $2 AND NOT revoked RETURNING id", key_id, team_id):
        raise HTTPException(404, "There is no such active key.")
    store.invalidate_cache()
    await audit(store.pool, role, "revoked key", team_id, key=key_id)
    return {"ok": True}


# ------------------------------------------------------------------ prompts
class VersionIn(Strict):
    messages: list[dict]
    settings: dict = {}
    note: str = Field(default="", max_length=300)
    description: str = Field(default="", max_length=300)


class PromoteIn(Strict):
    version: int = Field(ge=1, le=2**31 - 1)


async def _not_protected(request: Request, name: str, role: str) -> None:
    if role != "admin" and await request.app.state.store.pool.fetchval("SELECT protected FROM prompts WHERE name = $1", name):
        raise HTTPException(403, "This prompt is protected: only the admin can change it.")


@api.get("/prompts")
async def list_prompts(request: Request, _: str = Depends(may_look)):
    db = request.app.state.store.pool
    versions: dict[str, list] = {}
    for v in await db.fetch("SELECT * FROM prompt_versions ORDER BY prompt, version DESC"):
        messages = json.loads(v["messages"])
        versions.setdefault(v["prompt"], []).append({
            "version": v["version"], "messages": messages, "settings": json.loads(v["settings"]), "note": v["note"],
            "created_at": v["created_at"], "variables": find_variables(messages)})
    return {"prompts": [{**dict(p), "versions": versions.get(p["name"], [])}
                        for p in await db.fetch("SELECT * FROM prompts ORDER BY name")]}


@api.post("/prompts/{name}/versions", status_code=201)
async def add_version(request: Request, name: str, body: VersionIn, role: str = Depends(may_change)):
    await _not_protected(request, name, role)
    version = await request.app.state.prompts.create_version(name, body.messages, body.settings, body.note, body.description)
    await audit(request.app.state.store.pool, role, "added prompt version", f"{name}@{version}", note=body.note)
    return {"version": version}


@api.post("/prompts/{name}/promote")
async def promote(request: Request, name: str, body: PromoteIn, role: str = Depends(may_change)):
    await _not_protected(request, name, role)
    previous = await request.app.state.prompts.promote(name, body.version)
    await audit(request.app.state.store.pool, role, "promoted prompt", f"{name}@{body.version}", previous=previous)
    return {"live_version": body.version, "previous": previous}


# ------------------------------------------------------------------ evals
class DatasetIn(Strict):
    name: str
    scorer: str
    description: str = Field(default="", max_length=300)
    items: list[dict]


class RunIn(Strict):
    prompt: str
    versions: list[int]
    models: list[str]
    dataset: str


@api.get("/datasets")
async def list_datasets(request: Request, _: str = Depends(may_look)):
    rows = await request.app.state.store.pool.fetch(
        """SELECT d.*, (SELECT json_agg(json_build_object('item', i.item, 'variables', i.variables, 'expected', i.expected)
                        ORDER BY i.item) FROM dataset_items i WHERE i.dataset = d.name) AS items
           FROM datasets d ORDER BY name""")
    return {"datasets": [{**dict(r), "items": json.loads(r["items"] or "[]")} for r in rows], "scorers": SCORERS,
            "models": [m.qualified_name for m in request.app.state.router.catalog]}


@api.post("/datasets", status_code=201)
async def add_dataset(request: Request, body: DatasetIn, role: str = Depends(may_change)):
    db = request.app.state.store.pool
    await create_dataset(db, body.name, body.scorer, body.items, body.description)
    await audit(db, role, "created dataset", body.name, items=len(body.items))
    return {"name": body.name}


@api.get("/runs")
async def list_runs(request: Request, _: str = Depends(may_look)):
    rows = await request.app.state.store.pool.fetch(
        """SELECT r.*, (SELECT count(*) FROM eval_results e WHERE e.run_id = r.id) AS finished_calls,
                  (SELECT count(*) FROM dataset_items i WHERE i.dataset = r.dataset)
                      * cardinality(r.versions) * cardinality(r.models) AS total_calls
           FROM eval_runs r ORDER BY created_at DESC LIMIT 30""")
    return {"runs": [dict(r) for r in rows]}


@api.post("/runs", status_code=201)
async def start_run(request: Request, body: RunIn, role: str = Depends(may_change)):
    state = request.app.state
    known = {m.qualified_name for m in state.router.catalog}
    if unknown := set(body.models) - known:
        raise HTTPException(400, f"Unknown model: {', '.join(sorted(unknown))}.")
    if role == "judge":
        items = await state.store.pool.fetchval("SELECT count(*) FROM dataset_items WHERE dataset = $1", body.dataset)
        if items * len(set(body.versions)) * len(set(body.models)) > JUDGE_CALLS_PER_RUN:
            raise HTTPException(403, f"Judge runs are limited to {JUDGE_CALLS_PER_RUN} model calls (free quotas are small).")
        today = await state.store.pool.fetchval(
            "SELECT count(*) FROM eval_runs WHERE created_by = 'judge' AND created_at > now() - interval '24 hours'")
        if today >= JUDGE_RUNS_PER_DAY:
            raise HTTPException(403, f"Judges can start {JUDGE_RUNS_PER_DAY} runs a day (free quotas are small). "
                                     "Earlier runs are still here to look at.")
    try:
        run_id = await create_run(state.store.pool, state.limiter.redis, **body.model_dump(), created_by=role)
    except RedisError:
        raise HTTPException(503, "The run is saved, but the queue is down. It starts when the runner restarts.") from None
    await audit(state.store.pool, role, "started eval", run_id, **body.model_dump())
    return {"id": run_id}


@api.get("/runs/{run_id}")
async def show_run(request: Request, run_id: str, _: str = Depends(may_look)):
    db = request.app.state.store.pool
    run = await db.fetchrow("SELECT * FROM eval_runs WHERE id = $1", run_id)
    if run is None:
        raise HTTPException(404, "There is no such run.")
    results = await db.fetch(
        """SELECT e.version, e.model, e.item, e.output, e.correct, e.latency_ms, e.cost_inr::float8, e.error,
                  i.variables, i.expected
           FROM eval_results e LEFT JOIN dataset_items i ON i.dataset = $2 AND i.item = e.item
           WHERE run_id = $1 ORDER BY e.item, e.model, e.version""", run_id, run["dataset"])
    return {"run": dict(run), "summary": await summarise(db, run_id),
            "results": [{**dict(r), "variables": json.loads(r["variables"] or "{}")} for r in results]}


# ------------------------------------------------------------------ shadow traffic
@api.get("/shadow")
async def shadow_report(request: Request, role: str = Depends(may_look)):
    """Previews show what a team's users asked for, so only the admin sees them - except for the
    platform's own sample apps and teams made by judges."""
    db = request.app.state.store.pool
    samples = await db.fetch(
        """SELECT s.request_id, s.created_at, s.team_id, t.name AS team, t.created_by, primary_model, candidate_model,
                  primary_ms, candidate_ms, similarity, same_tools, valid_json, error, primary_text, candidate_text
           FROM shadow_results s JOIN teams t ON t.id = s.team_id ORDER BY s.created_at DESC LIMIT 20""")
    shown = [dict(r) for r in samples]
    for s in shown:
        if role != "admin" and s["created_by"] not in ("judge", "system"):
            s["primary_text"] = s["candidate_text"] = None
    return {"report": await report(db), "samples": shown, "skipped": request.app.state.shadow.skipped}


@api.get("/audit")
async def audit_entries(request: Request, _: str = Depends(may_look)):
    rows = await request.app.state.store.pool.fetch("SELECT * FROM audit_log ORDER BY id DESC LIMIT 100")
    return {"entries": [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]}


router.include_router(api)
