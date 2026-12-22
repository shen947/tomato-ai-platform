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
  3. try it; retry with jittered exponential backoff on 429, 5xx and timeouts
  4. still failing -> next candidate. A 400 is not retried on that provider, but another
     provider gets one chance: "bad API key" and "model produced an invalid tool call" are
     also 400s. If every provider that answered rejected the request, the caller gets the 400.

One deadline covers the whole walk, so a caller never waits for every timeout in turn.
"""
import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from .providers import DEFAULT_CATALOG, ModelInfo, ProviderError, prepare_messages
from .resilience import CircuitBreaker, LatencyTracker, backoff_delay

log = logging.getLogger(__name__)


@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str  # ok | error | chaos | circuit_open
    status: int | None = None
    latency_ms: float = 0.0

    def __str__(self) -> str:
        """e.g. "gemini/gemini-3.8-flash:timeout:8000ms", for headers, errors and logs."""
        if self.outcome in ("chaos", "circuit_open"):
            return f"{self.provider}/{self.model}:{self.outcome}"
        result = self.status if self.status is not None else "timeout"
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

    @property
    def provider_ms(self) -> float:
        """Time spent waiting on providers; the rest of the latency is gateway overhead."""
        return sum(a.latency_ms for a in self.attempts)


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

    def provider_names(self) -> list[str]:
        return sorted(self.providers)

    # ---------- executing ----------
    def _upstream_body(self, body: dict, model: ModelInfo) -> dict:
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        out["model"] = model.model
        out["messages"] = prepare_messages(model.provider, body["messages"])
        # All catalog models "think" first, and thinking is billed as output. Keep it short
        # unless the caller asks otherwise.
        out.setdefault("reasoning_effort", "low")
        return out

    async def complete(self, body: dict, policy: str, chaos_fail: set[str]) -> tuple[dict, RouteResult]:
        """Non-streaming request: returns (provider response JSON, route info)."""
        async def call(provider, upstream_body):
            return await provider.complete(upstream_body)
        return await self._run(body, policy, chaos_fail, call)

    async def stream(self, body: dict, policy: str, chaos_fail: set[str]) -> tuple[AsyncIterator[dict], RouteResult]:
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
        return await self._run(body, policy, chaos_fail, call)

    async def _run(self, body: dict, policy: str, chaos_fail: set[str], call):
        """The fallback walk. `call(provider, upstream_body)` performs one attempt."""
        ranked = self.candidates(body.get("model"), policy, bool(body.get("tools")))
        ordered = sorted(ranked, key=self._cooling_down)  # stable sort: False before True
        deadline = time.monotonic() + self.settings.request_deadline_s
        attempts: list[Attempt] = []
        rejected: dict[str, ProviderError] = {}  # provider -> its 400

        for model in ordered:
            if model.provider in chaos_fail:
                # Simulated outage for THIS request only — must not trip the real breaker.
                attempts.append(Attempt(model.provider, model.model, "chaos", 503))
                continue
            if model.provider in rejected:
                continue
            breaker = self.breakers[model.provider]
            for attempt_no in range(self.settings.max_attempts_per_model):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AllProvidersFailed(attempts)
                if not breaker.allow_request():
                    attempts.append(Attempt(model.provider, model.model, "circuit_open"))
                    break
                started = time.perf_counter()
                try:
                    async with asyncio.timeout(min(self.settings.provider_timeout_s, remaining)):
                        result = await call(self.providers[model.provider], self._upstream_body(body, model))
                except TimeoutError:
                    err = ProviderError(model.provider, None, "timed out")
                except ProviderError as e:
                    err = e
                except BaseException:  # client hung up, or a bug of ours: free the probe slot
                    breaker.release()
                    raise
                else:
                    ms = (time.perf_counter() - started) * 1000
                    breaker.record_success()
                    self.latency.observe(model.qualified_name, ms)
                    attempts.append(Attempt(model.provider, model.model, "ok", 200, ms))
                    return result, RouteResult(model, ranked[0], attempts)

                ms = (time.perf_counter() - started) * 1000
                attempts.append(Attempt(model.provider, model.model, "error", err.status, ms))
                log.warning("attempt failed: %s: %s", attempts[-1], err.message[:300])
                if err.provider_unhealthy:
                    breaker.record_failure()
                else:
                    breaker.record_success()  # it answered, so it is up
                if err.status in (400, 422):
                    rejected[model.provider] = err

                last_try = attempt_no + 1 >= self.settings.max_attempts_per_model
                long_wait = err.retry_after is not None and err.retry_after > 2
                if err.status == 429 and (last_try or long_wait):
                    pause = err.retry_after or self.settings.quota_cooldown_s
                    self.cooldown_until[model.qualified_name] = time.monotonic() + pause
                    break
                if not err.retryable or last_try:
                    break
                await asyncio.sleep(backoff_delay(attempt_no, err.retry_after))

        # All failures were rejections (400) -> the request is at fault, not the providers.
        if rejected and all(a.outcome != "error" or a.status in (400, 422) for a in attempts):
            raise CallerError(next(iter(rejected.values())), attempts)
        raise AllProvidersFailed(attempts)
