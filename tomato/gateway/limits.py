"""Budgets (tokens and ₹, per team and month) and requests per minute (per key).

admit()   before the provider call: one atomic Lua script checks all limits and reserves the
          estimated cost, so parallel requests cannot all slip under the same budget.
settle()  after it: swaps the reservation for the real numbers the provider reported.

A request is admitted while `spent + reserved < budget`. The estimate of the request itself is
not included: we only learn the real cost afterwards, so a budget can be overshot by the last
request it admitted, but not by a burst of them.

If Redis is down we do not fail requests: requests per minute are counted in this process and
budgets are read straight from the Postgres ledger until Redis is back.
"""
import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

from ..controlplane.store import AuthContext
from .usage import Ledger, month_start

log = logging.getLogger(__name__)
WINDOW_S = 60
RESERVATION_TTL_S = 180   # a crashed gateway cannot hold budget hostage for longer than this
USAGE_TTL_S = 40 * 86400  # outlives the month it belongs to

# KEYS: 1 requests-per-minute zset, 2 month usage hash, 3 reservations zset
# ARGV: 1 request id, 2 rpm, 3 token budget (-1 = none), 4 ₹ budget (-1 = none),
#       5 estimated tokens, 6 estimated ₹, 7 window seconds, 8 reservation TTL
ADMIT_LUA = """
local t = redis.call('TIME')
local now = t[1] + t[2] / 1000000
if redis.call('EXISTS', KEYS[2]) == 0 then return {'load'} end

redis.call('ZREMRANGEBYSCORE', KEYS[3], '-inf', now)
local tokens = tonumber(redis.call('HGET', KEYS[2], 'tokens'))
local inr = tonumber(redis.call('HGET', KEYS[2], 'inr'))
for _, m in ipairs(redis.call('ZRANGE', KEYS[3], 0, -1)) do
  local _, _, rt, ri = string.find(m, '|([^|]+)|([^|]+)$')
  tokens = tokens + tonumber(rt)
  inr = inr + tonumber(ri)
end
local token_budget, inr_budget = tonumber(ARGV[3]), tonumber(ARGV[4])
if token_budget >= 0 and tokens >= token_budget then return {'token_budget', tostring(tokens)} end
if inr_budget >= 0 and inr >= inr_budget then return {'inr_budget', tostring(inr)} end

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - ARGV[7])
local used = redis.call('ZCARD', KEYS[1])
if used >= tonumber(ARGV[2]) then
  local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
  local wait = ARGV[7]
  if oldest[2] then wait = oldest[2] + ARGV[7] - now end
  return {'rpm', tostring(wait)}
end
redis.call('ZADD', KEYS[1], now, ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[7])
redis.call('ZADD', KEYS[3], now + ARGV[8], ARGV[1] .. '|' .. ARGV[5] .. '|' .. ARGV[6])
redis.call('EXPIRE', KEYS[3], ARGV[8])
return {'ok', tostring(ARGV[2] - used - 1)}
"""

# KEYS: 1 month usage hash, 2 reservations zset   ARGV: 1 reservation member, 2 tokens, 3 ₹
# If the hash is gone (Redis restarted) we skip it: the next admit() reloads it from Postgres.
SETTLE_LUA = """
redis.call('ZREM', KEYS[2], ARGV[1])
if redis.call('EXISTS', KEYS[1]) == 1 then
  redis.call('HINCRBY', KEYS[1], 'tokens', ARGV[2])
  redis.call('HINCRBYFLOAT', KEYS[1], 'inr', ARGV[3])
end
return 1
"""


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex


class LimitExceeded(Exception):
    def __init__(self, code: str, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after


@dataclass
class Reservation:
    request_id: str
    team_id: str
    member: str
    rpm_limit: int
    rpm_remaining: int


class Limiter:
    def __init__(self, redis: Redis, ledger: Ledger, default_rpm: int):
        self.redis = redis
        self.ledger = ledger
        self.default_rpm = default_rpm
        self._admit = redis.register_script(ADMIT_LUA)
        self._settle = redis.register_script(SETTLE_LUA)
        self._local_rpm: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def _keys(team_id: str) -> tuple[str, str]:
        # {braces} keep one team's keys on the same shard in a Redis Cluster
        return f"usage:{{{team_id}}}:{month_start():%Y-%m}", f"reserved:{{{team_id}}}"

    async def admit(self, ctx: AuthContext, est_tokens: int, est_inr: float) -> Reservation:
        team, request_id = ctx.team, new_request_id()
        rpm = team.rpm_limit if team.rpm_limit is not None else self.default_rpm
        usage_key, reserved_key = self._keys(team.id)
        est = f"{est_tokens}|{est_inr:.8f}"
        try:
            for _ in range(2):
                verdict, *detail = [x.decode() for x in await self._admit(
                    keys=[f"rpm:{{{team.id}}}:{ctx.key_id}", usage_key, reserved_key],
                    args=[request_id, rpm, -1 if team.token_budget is None else team.token_budget,
                          -1 if team.budget_inr is None else team.budget_inr,
                          *est.split("|"), WINDOW_S, RESERVATION_TTL_S])]
                if verdict != "load":
                    break
                await self._load_usage(team.id, usage_key)
        except RedisError as e:
            log.warning("redis unavailable, using local limits: %s", e)
            verdict, *detail = await self._admit_without_redis(ctx, rpm)

        if verdict != "ok":
            raise self._error(verdict, float(detail[0]), team, rpm)
        return Reservation(request_id, team.id, f"{request_id}|{est}", rpm, int(float(detail[0])))

    async def settle(self, r: Reservation, tokens: int, inr: float) -> None:
        usage_key, reserved_key = self._keys(r.team_id)
        try:
            await self._settle(keys=[usage_key, reserved_key], args=[r.member, tokens, f"{inr:.8f}"])
        except RedisError as e:
            log.warning("could not settle %s in redis: %s", r.request_id, e)

    async def usage(self, team_id: str) -> tuple[int, float]:
        """Month to date, including requests whose ledger row is still being written."""
        usage_key, _ = self._keys(team_id)
        try:
            await self._load_usage(team_id, usage_key)
            tokens, inr = await self.redis.hmget(usage_key, "tokens", "inr")
            return int(tokens), float(inr)
        except (RedisError, TypeError):
            return await self.ledger.month_to_date(team_id)

    async def _load_usage(self, team_id: str, usage_key: str) -> None:
        if await self.redis.exists(usage_key):
            return
        tokens, inr = await self.ledger.month_to_date(team_id)
        # Both fields in one step and only if still absent, so parallel loaders cannot
        # overwrite spend that was settled in the meantime.
        await self.redis.eval(
            "if redis.call('EXISTS', KEYS[1]) == 0 then "
            "redis.call('HSET', KEYS[1], 'tokens', ARGV[1], 'inr', ARGV[2]); "
            "redis.call('EXPIRE', KEYS[1], ARGV[3]) end return 1",
            1, usage_key, tokens, f"{inr:.8f}", USAGE_TTL_S)

    async def _admit_without_redis(self, ctx: AuthContext, rpm: int) -> tuple[str, str]:
        team = ctx.team
        if team.budget_inr is not None or team.token_budget is not None:
            tokens, inr = await self.ledger.month_to_date(team.id)
            if team.token_budget is not None and tokens >= team.token_budget:
                return "token_budget", str(tokens)
            if team.budget_inr is not None and inr >= team.budget_inr:
                return "inr_budget", str(inr)
        now, recent = time.monotonic(), self._local_rpm[ctx.key_id]
        while recent and now - recent[0] >= WINDOW_S:
            recent.popleft()
        if len(recent) >= rpm:
            return "rpm", str(recent[0] + WINDOW_S - now if recent else WINDOW_S)
        recent.append(now)
        return "ok", str(rpm - len(recent))

    @staticmethod
    def _error(verdict: str, value: float, team, rpm: int) -> LimitExceeded:
        if verdict == "rpm":
            wait = max(1, int(value) + 1)
            return LimitExceeded("rate_limit_exceeded",
                                 f"Rate limit of {rpm} requests per minute reached. Try again in {wait}s.", wait)
        limit, used = ((f"₹{team.budget_inr:,.4f}", f"₹{value:,.4f}") if verdict == "inr_budget"
                       else (f"{team.token_budget:,} tokens", f"{int(value):,} tokens"))
        return LimitExceeded("budget_exceeded",
                             f"Monthly budget of {limit} is used up ({used} used or reserved). "
                             "It resets on the 1st of next month (IST).")
