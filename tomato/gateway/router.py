"""Routing + fallback: decides which (provider, model) serves a request, in what order,
and walks that list until one succeeds.

Order of candidates
  - Known model requested ("llama-3.3-70b-versatile" or "groq/llama-3.3-70b-versatile"):
    that model first, then models on OTHER providers (an outage usually takes the whole
    provider down), then the same provider's other models. Fallbacks are sorted by policy.
  - Unknown model or "auto": every model, sorted by the team's policy.

For each candidate
  1. skip if the chaos header marks its provider as failing (test hook, per request only)
  2. skip if that provider's circuit breaker is open
  3. try up to `max_attempts` times with jittered exponential backoff on retryable errors
  4. on a fallback-eligible error move to the next candidate; on a caller error (400) stop
"""
import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from .providers import DEFAULT_CATALOG, ModelInfo, ProviderError
from .resilience import CircuitBreaker, LatencyTracker, backoff_delay


@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str  # ok | error | chaos | circuit_open
    status: int | None = None
    latency_ms: float = 0.0


@dataclass
class RouteResult:
    model: ModelInfo
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fallback(self) -> bool:
        """True when the request was served by something other than the first choice."""
        return any(a.outcome != "ok" for a in self.attempts)


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[Attempt]):
        super().__init__("all providers failed")
        self.attempts = attempts


class CallerError(Exception):
    """Provider rejected the request itself (e.g. 400) — retrying elsewhere won't help."""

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

    # ---------- choosing the order ----------
    def _policy_key(self, policy: str):
        if policy == "fastest":
            return lambda m: self.latency.get(m.qualified_name, m.latency_prior_ms)
        if policy == "quality":
            return lambda m: (-m.quality, m.input_inr_per_m + m.output_inr_per_m)
        # cheapest (default): blended price, assuming output ~1/3 of tokens
        return lambda m: m.input_inr_per_m * 2 + m.output_inr_per_m

    def find_model(self, requested: str | None) -> ModelInfo | None:
        if not requested:
            return None
        for m in self.catalog:
            if requested in (m.model, m.qualified_name):
                return m
        return None

    def candidates(self, requested: str | None, policy: str, needs_tools: bool = False) -> list[ModelInfo]:
        pool = [m for m in self.catalog if m.supports_tools or not needs_tools]
        ranked = sorted(pool, key=self._policy_key(policy))
        primary = self.find_model(requested)
        if primary is None or primary not in pool:
            return ranked
        others = [m for m in ranked if m.provider != primary.provider]
        same = [m for m in ranked if m.provider == primary.provider and m != primary]
        return [primary, *others, *same]

    def provider_names(self) -> list[str]:
        return sorted(self.providers)

    # ---------- executing ----------
    def _upstream_body(self, body: dict, model: ModelInfo) -> dict:
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        out["model"] = model.model
        return out

    async def complete(self, body: dict, policy: str, chaos_fail: set[str]) -> tuple[dict, RouteResult]:
        """Non-streaming request: returns (provider response JSON, route info)."""
        async def call(provider, upstream_body, _model):
            return await provider.complete(upstream_body)
        return await self._run(body, policy, chaos_fail, call)

    async def stream(self, body: dict, policy: str, chaos_fail: set[str]) -> tuple[AsyncIterator[dict], RouteResult]:
        """Streaming request. We only commit to a provider once its FIRST chunk arrives:
        until then any failure can still fall back. After the first byte reaches the client
        we can't switch providers, so a mid-stream failure is reported as an SSE error event."""
        async def call(provider, upstream_body, _model):
            gen = provider.stream(upstream_body)
            try:
                first = await gen.__anext__()
            except StopAsyncIteration:
                raise ProviderError(provider.name, 502, "empty stream") from None

            async def chained():
                yield first
                async for chunk in gen:
                    yield chunk
            return chained()
        return await self._run(body, policy, chaos_fail, call)

    async def _run(self, body: dict, policy: str, chaos_fail: set[str], call):
        """Shared fallback loop. `call(provider, upstream_body, model)` performs one attempt."""
        requested = body.get("model")
        needs_tools = bool(body.get("tools"))
        attempts: list[Attempt] = []
        for model in self.candidates(requested, policy, needs_tools):
            if model.provider in chaos_fail:
                # Simulated outage for THIS request only — must not trip the real breaker.
                attempts.append(Attempt(model.provider, model.model, "chaos", 503))
                continue
            breaker = self.breakers[model.provider]
            for attempt_no in range(self.settings.max_attempts_per_provider):
                if not breaker.allow_request():
                    attempts.append(Attempt(model.provider, model.model, "circuit_open"))
                    break
                started = time.perf_counter()
                try:
                    result = await call(self.providers[model.provider], self._upstream_body(body, model), model)
                except ProviderError as err:
                    ms = (time.perf_counter() - started) * 1000
                    attempts.append(Attempt(model.provider, model.model, "error", err.status, ms))
                    if err.retryable:
                        breaker.record_failure()
                    else:
                        breaker.record_success()  # provider answered; it's healthy
                    if not err.fallback_eligible:
                        raise CallerError(err, attempts) from err
                    if err.retryable and attempt_no + 1 < self.settings.max_attempts_per_provider:
                        await asyncio.sleep(backoff_delay(attempt_no, err.retry_after))
                        continue
                    break  # next candidate
                ms = (time.perf_counter() - started) * 1000
                breaker.record_success()
                self.latency.observe(model.qualified_name, ms)
                attempts.append(Attempt(model.provider, model.model, "ok", 200, ms))
                return result, RouteResult(model, attempts)
        raise AllProvidersFailed(attempts)
