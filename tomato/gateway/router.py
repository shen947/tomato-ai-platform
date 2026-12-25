"""Routing + fallback: decides which (provider, model) serves a request, in what order,
and walks that list until one succeeds.

Order of candidates
  - Known model requested ("gemini-3.8-flash" or "gemini/gemini-3.8-flash"): that model
    first, then models on OTHER providers (an outage usually takes the whole provider down),
    then the same provider's other models. Fallbacks are sorted by policy.
  - Unknown model or "auto": every model, sorted by the team's policy.
  - Models whose quota ran out recently (429) move to the back, but stay as a last resort.

For each candidate
  1. skip if the chaos header marks its provider as failing (test hook, per request only)
  2. skip if that provider's circuit breaker is open
  3. try it; retry with jittered exponential backoff on 429 and 5xx
     (not after a timeout: a model that just hung would probably hang again)
  4. still failing -> next candidate. A 400 is not retried on that provider, but another
     provider gets one chance: "bad API key" and "model produced an invalid tool call" are
     also 400s. If every provider that answered rejected the request, the caller gets the 400.

If every candidate failed, there is one last round with a single try each. It ignores open
breakers, because by then the only alternative is to return an error.

Hedging: when the platform chose the model and there is no answer after a few seconds, a second
walker continues with the next candidate while the first keeps waiting. The first answer wins and
the other call is cancelled. A model the caller asked for by name is never hedged: a slow answer
from it is better than a quick one from a different model.

One deadline covers everything, so a caller never waits for every timeout in turn.
"""
import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from .providers import DEFAULT_CATALOG, ModelInfo, ProviderError, prepare_messages
from .resilience import BreakerState, CircuitBreaker, LatencyTracker, backoff_delay

log = logging.getLogger(__name__)


@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str  # ok | error | chaos | circuit_open | abandoned (another walker was faster)
    status: int | None = None
    latency_ms: float = 0.0

    def __str__(self) -> str:
        """e.g. "gemini/gemini-3.8-flash:timeout:8000ms", for headers, errors and logs."""
        if self.outcome in ("chaos", "circuit_open"):
            return f"{self.provider}/{self.model}:{self.outcome}"
        result = self.status or ("abandoned" if self.outcome == "abandoned" else "timeout")
        return f"{self.provider}/{self.model}:{result}:{self.latency_ms:.0f}ms"


@dataclass
class RouteResult:
    model: ModelInfo
    first_choice: ModelInfo
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fallback(self) -> bool:
        """Served by something other than the first choice (a retry alone is not a fallback)."""
        return self.model != self.first_choice


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[Attempt]):
        super().__init__("all providers failed")
        self.attempts = attempts


class CallerError(Exception):
    """Every provider that answered rejected the request itself."""

    def __init__(self, err: ProviderError, attempts: list[Attempt]):
        super().__init__(err.message)
        self.err = err
        self.attempts = attempts


class Router:
    def __init__(self, providers: dict, settings, catalog: list[ModelInfo] | None = None):
        self.providers = providers
        self.settings = settings
        self.catalog = [m for m in (catalog or DEFAULT_CATALOG) if m.provider in providers]
        self.breakers = {
            name: CircuitBreaker(settings.breaker_failure_threshold, settings.breaker_window_s,
                                 settings.breaker_cooldown_s)
            for name in providers
        }
        self.latency = LatencyTracker()
        self.cooldown_until: dict[str, float] = {}  # qualified model name -> monotonic time

    # ---------- choosing the order ----------
    def _policy_key(self, policy: str):
        if policy == "fastest":
            return lambda m: self.latency.get(m.qualified_name, m.latency_prior_ms)
        if policy == "quality":
            return lambda m: (-m.quality, sum(m.price_inr()))
        # cheapest (default): blended price, assuming output is about 1/3 of the tokens
        return lambda m: m.price_inr()[0] * 2 + m.price_inr()[1]

    def find_model(self, requested: str | None) -> ModelInfo | None:
        for m in self.catalog:
            if requested in (m.model, m.qualified_name):
                return m
        return None

    def candidates(self, requested: str | None, policy: str, needs_tools: bool = False) -> list[ModelInfo]:
        """Preference order, before any health information is applied."""
        pool = [m for m in self.catalog if m.supports_tools or not needs_tools]
        ranked = sorted(pool, key=self._policy_key(policy))
        primary = self.find_model(requested)
        if primary is None or primary not in pool:
            return ranked
        others = [m for m in ranked if m.provider != primary.provider]
        same = [m for m in ranked if m.provider == primary.provider and m != primary]
        return [primary, *others, *same]

    def _cooling_down(self, model: ModelInfo) -> bool:
        return self.cooldown_until.get(model.qualified_name, 0) > time.monotonic()

    def healthy(self, model: ModelInfo) -> bool:
        return self.breakers[model.provider].state == BreakerState.CLOSED and not self._cooling_down(model)

    async def ask_directly(self, model: ModelInfo, body: dict) -> dict:
        """One try, without fallback and without telling the circuit breaker. For shadow traffic."""
        try:
            async with asyncio.timeout(self.settings.provider_timeout_s):
                return await self.providers[model.provider].complete(self._upstream_body(body, model))
        except TimeoutError:
            raise ProviderError(model.provider, None, "timed out") from None

    def provider_names(self) -> list[str]:
        return sorted(self.providers)

    # ---------- executing ----------
    def _upstream_body(self, body: dict, model: ModelInfo) -> dict:
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        out["model"] = model.model
        out["messages"] = prepare_messages(model.provider, body["messages"])
        for field_name, value in model.defaults:
            out.setdefault(field_name, value)
        return out

    async def complete(self, body: dict, policy: str, chaos_fail: set[str], pinned: bool = False) -> tuple[dict, RouteResult]:
        """Non-streaming request: returns (provider response JSON, route info)."""
        async def call(provider, upstream_body):
            return await provider.complete(upstream_body)
        return await self._run(body, policy, chaos_fail, call, self.settings.hedge_after_s, pinned)

    async def stream(self, body: dict, policy: str, chaos_fail: set[str],
                     pinned: bool = False) -> tuple[AsyncIterator[dict], RouteResult]:
        """Streaming request. We only commit to a provider once its FIRST chunk arrives:
        until then any failure can still fall back. After the first byte reaches the client
        we can't switch providers, so a mid-stream failure is reported as an SSE error event
        (and counted against the provider's circuit breaker)."""
        async def call(provider, upstream_body):
            gen = provider.stream(upstream_body)
            try:
                first = await gen.__anext__()
            except StopAsyncIteration:
                raise ProviderError(provider.name, 502, "empty stream") from None

            async def chained():
                try:
                    yield first
                    async for chunk in gen:
                        yield chunk
                except ProviderError as err:
                    if err.provider_unhealthy:
                        self.breakers[provider.name].record_failure()
                    raise
                finally:
                    await gen.aclose()  # client hung up: stop paying for tokens nobody reads
            return chained()
        return await self._run(body, policy, chaos_fail, call, self.settings.hedge_stream_after_s, pinned)

    async def _run(self, body: dict, policy: str, chaos_fail: set[str], call, hedge_after_s: float,
                   pinned: bool):
        """Starts walkers over one shared list of candidates and returns the first answer.
        `pinned` leaves only the requested model in that list."""
        requested = self.find_model(body.get("model"))
        ranked = self.candidates(body.get("model"), policy, bool(body.get("tools")))
        if pinned:
            ranked = ranked[:1]
        walk = Walk(body, chaos_fail, call, deadline=time.monotonic() + self.settings.request_deadline_s)
        # Simulated outages apply to THIS request only and must not trip the real breaker.
        walk.attempts += [Attempt(m.provider, m.model, "chaos", 503) for m in ranked if m.provider in chaos_fail]
        usable = [m for m in ranked if m.provider not in chaos_fail]
        ordered = sorted(usable, key=self._cooling_down)  # stable sort: False before True
        # Shared by all walkers, so no two of them ever try the same candidate in a round.
        plan = iter([(m, False) for m in ordered] + [(m, True) for m in ordered])

        may_hedge = requested is None or requested not in usable
        walkers = {asyncio.create_task(self._walk(plan, walk))}
        try:
            while walkers:
                hedge_now = may_hedge and len(walkers) < self.settings.max_parallel_attempts
                done, walkers = await asyncio.wait(
                    walkers, timeout=hedge_after_s if hedge_now else None, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    walkers.add(asyncio.create_task(self._walk(plan, walk)))
                for task in done:
                    if (won := task.result()) is not None:
                        done.discard(task)
                        walkers |= done  # finished in the same instant: cleaned up below
                        result, model = won
                        return result, RouteResult(model, ranked[0], walk.attempts)
        finally:
            await self._stop(walkers)

        # Every failure was a rejection (400) -> the request is at fault, not the providers.
        if walk.rejected and all(a.outcome != "error" or a.status in (400, 422) for a in walk.attempts):
            raise CallerError(next(iter(walk.rejected.values())), walk.attempts)
        raise AllProvidersFailed(walk.attempts)

    @staticmethod
    async def _stop(walkers: set[asyncio.Task]) -> None:
        for task in walkers:
            task.cancel()
        for outcome in await asyncio.gather(*walkers, return_exceptions=True):
            if isinstance(outcome, tuple) and hasattr(outcome[0], "aclose"):
                await outcome[0].aclose()  # a second stream that opened just too late

    async def _walk(self, plan, walk: "Walk"):
        """Tries candidates until one answers. Returns (result, model), or None when none is left."""
        for model, last_round in plan:
            if model.provider in walk.rejected:
                continue
            result = await self._try_model(model, walk, last_round)
            if result is not None:
                return result, model
        return None

    async def _try_model(self, model: ModelInfo, walk: "Walk", last_round: bool):
        breaker = self.breakers[model.provider]
        tries = 1 if last_round else self.settings.max_attempts_per_model
        for attempt_no in range(tries):
            remaining = walk.deadline - time.monotonic()
            if remaining <= 0:
                return None
            if not last_round and not breaker.allow_request():
                walk.attempts.append(Attempt(model.provider, model.model, "circuit_open"))
                return None
            started = time.perf_counter()
            elapsed_ms = lambda: (time.perf_counter() - started) * 1000
            try:
                async with asyncio.timeout(min(self.settings.provider_timeout_s, remaining)):
                    result = await walk.call(self.providers[model.provider], self._upstream_body(walk.body, model))
            except TimeoutError:
                err = ProviderError(model.provider, None, "timed out")
            except ProviderError as e:
                err = e
            except BaseException:  # another walker won, the client hung up, or a bug of ours
                breaker.release()  # free the half-open probe slot
                walk.attempts.append(Attempt(model.provider, model.model, "abandoned", None, elapsed_ms()))
                raise
            else:
                ms = elapsed_ms()
                breaker.record_success()
                self.latency.observe(model.qualified_name, ms)
                walk.attempts.append(Attempt(model.provider, model.model, "ok", 200, ms))
                return result

            attempt = Attempt(model.provider, model.model, "error", err.status, elapsed_ms())
            walk.attempts.append(attempt)
            log.warning("attempt failed: %s: %s", attempt, " ".join(err.message[:300].split()))
            if err.provider_unhealthy:
                breaker.record_failure()
            else:
                breaker.record_success()  # it answered, so it is up
            if err.status in (400, 422):
                walk.rejected[model.provider] = err

            last_try = attempt_no + 1 >= tries
            long_wait = err.retry_after is not None and err.retry_after > 2
            if err.status == 429 and (last_try or long_wait):
                pause = err.retry_after or self.settings.quota_cooldown_s
                self.cooldown_until[model.qualified_name] = time.monotonic() + pause
                return None
            # A model that just hung is likely to hang again, so a timeout moves straight on.
            if not err.retryable or err.status is None or last_try:
                return None
            await asyncio.sleep(backoff_delay(attempt_no, err.retry_after))
        return None


@dataclass
class Walk:
    """What the walkers of one request share."""
    body: dict
    chaos_fail: set[str]
    call: Callable
    deadline: float
    attempts: list[Attempt] = field(default_factory=list)
    rejected: dict[str, ProviderError] = field(default_factory=dict)  # provider -> its 400
