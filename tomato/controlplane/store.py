"""Control-plane data access: teams and API keys.

The gateway calls `authenticate()` on every request. To keep Postgres off the hot path,
successful lookups are cached in process for `key_cache_ttl_s` seconds. A revoked key
therefore keeps working for at most that long — a deliberate trade-off (documented in
ARCHITECTURE.md).
"""
import hashlib
import secrets
import time
import uuid
from dataclasses import dataclass, field

import asyncpg

VALID_POLICIES = {"cheapest", "fastest", "quality"}


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


@dataclass
class Team:
    id: str
    name: str
    routing_policy: str = "cheapest"
    rpm_limit: int | None = None
    budget_inr: float | None = None
    token_budget: int | None = None
    blocked_topics: list[str] = field(default_factory=list)
    cache_enabled: bool = True
    cache_threshold: float | None = None
    cache_ttl_s: int | None = None
    shadow_model: str | None = None
    shadow_percent: int = 100


@dataclass
class AuthContext:
    team: Team
    key_id: str


def _row_to_team(row) -> Team:
    return Team(
        id=row["id"],
        name=row["name"],
        routing_policy=row["routing_policy"],
        rpm_limit=row["rpm_limit"],
        budget_inr=float(row["budget_inr"]) if row["budget_inr"] is not None else None,
        token_budget=row["token_budget"],
        blocked_topics=list(row["blocked_topics"] or []),
        cache_enabled=row["cache_enabled"],
        cache_threshold=row["cache_threshold"],
        cache_ttl_s=row["cache_ttl_s"],
        shadow_model=row["shadow_model"],
        shadow_percent=row["shadow_percent"],
    )


class ControlPlaneStore:
    def __init__(self, pool: asyncpg.Pool, key_cache_ttl_s: float = 30.0):
        self.pool = pool
        self.key_cache_ttl_s = key_cache_ttl_s
        self._key_cache: dict[str, tuple[float, AuthContext]] = {}

    async def create_team(
        self,
        name: str,
        routing_policy: str = "cheapest",
        rpm_limit: int | None = None,
        budget_inr: float | None = None,
        token_budget: int | None = None,
        blocked_topics: list[str] | None = None,
        cache_enabled: bool = True,
        cache_threshold: float | None = None,
        cache_ttl_s: int | None = None,
        is_system: bool = False,
        created_by: str = "eval-hook",
        shadow_model: str | None = None,
        shadow_percent: int = 100,
    ) -> Team:
        if routing_policy not in VALID_POLICIES:
            raise ValueError(f"routing_policy must be one of {sorted(VALID_POLICIES)}")
        team_id = "team_" + uuid.uuid4().hex[:12]
        row = await self.pool.fetchrow(
            """INSERT INTO teams (id, name, routing_policy, rpm_limit, budget_inr, token_budget, blocked_topics,
                                  cache_enabled, cache_threshold, cache_ttl_s, is_system,
                                  created_by, shadow_model, shadow_percent)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14) RETURNING *""",
            team_id, name, routing_policy, rpm_limit, budget_inr, token_budget, blocked_topics or [],
            cache_enabled, cache_threshold, cache_ttl_s, is_system, created_by, shadow_model, shadow_percent,
        )
        return _row_to_team(row)

    async def create_key(self, team_id: str) -> tuple[str, str]:
        """Returns (key_id, raw_key). The raw key is never stored."""
        raw = "tmt_" + secrets.token_urlsafe(32)
        key_id = "key_" + uuid.uuid4().hex[:12]
        await self.pool.execute(
            "INSERT INTO api_keys (id, team_id, key_hash, key_prefix) VALUES ($1, $2, $3, $4)",
            key_id, team_id, hash_key(raw), raw[:10],
        )
        return key_id, raw

    async def authenticate(self, raw_key: str) -> AuthContext | None:
        digest = hash_key(raw_key)
        cached = self._key_cache.get(digest)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        row = await self.pool.fetchrow(
            """SELECT k.id AS key_id, t.* FROM api_keys k JOIN teams t ON t.id = k.team_id
               WHERE k.key_hash = $1 AND NOT k.revoked""",
            digest,
        )
        if row is None:
            return None
        ctx = AuthContext(team=_row_to_team(row), key_id=row["key_id"])
        self._key_cache[digest] = (time.monotonic() + self.key_cache_ttl_s, ctx)
        return ctx

    def invalidate_cache(self) -> None:
        self._key_cache.clear()


async def system_key(store: ControlPlaneStore, team_name: str, **limits) -> str:
    """An API key for one of the platform's own apps. It is made on every start and only exists in
    that process's memory. Keys of the last hour stay valid, because during a deploy the old
    process is still working."""
    team_id = await store.pool.fetchval("SELECT id FROM teams WHERE is_system AND name = $1", team_name)
    if team_id is None:
        team_id = (await store.create_team(team_name, cache_enabled=False, is_system=True, created_by="system", **limits)).id
    await store.pool.execute(
        "UPDATE api_keys SET revoked = TRUE WHERE team_id = $1 AND created_at < now() - interval '1 hour'", team_id)
    return (await store.create_key(team_id))[1]
