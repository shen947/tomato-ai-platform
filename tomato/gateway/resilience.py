"""Circuit breaker, retry backoff and live latency tracking — one breaker per provider.

Circuit breaker states:
  CLOSED    normal. Each retryable failure is timestamped; if `threshold` failures land
            inside the rolling `window_s`, the breaker OPENS.
  OPEN      the provider is skipped entirely (no network call) until `cooldown_s` passes.
  HALF_OPEN after the cooldown exactly ONE request is let through as a probe.
            Probe succeeds -> CLOSED (failure history cleared). Probe fails -> OPEN again.

State is kept in process memory. With one gateway instance that is exact; with many,
each instance learns independently (they converge within `threshold` failures each).
Moving it to Redis is the 10x-traffic upgrade — see ARCHITECTURE.md.
"""
import random
import time
from collections import deque
from enum import Enum


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, threshold: int = 5, window_s: float = 30.0, cooldown_s: float = 20.0,
                 clock=time.monotonic):
        self.threshold = threshold
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.state = BreakerState.CLOSED
        self.failures: deque[float] = deque()
        self.opened_at = 0.0
        self.probe_in_flight = False

    def allow_request(self) -> bool:
        if self.state == BreakerState.CLOSED:
            return True
        if self.state == BreakerState.OPEN:
            if self.clock() - self.opened_at >= self.cooldown_s:
                self.state = BreakerState.HALF_OPEN
                self.probe_in_flight = False
            else:
                return False
        # HALF_OPEN: only one probe at a time
        if self.probe_in_flight:
            return False
        self.probe_in_flight = True
        return True

    def record_success(self) -> None:
        self.state = BreakerState.CLOSED
        self.failures.clear()
        self.probe_in_flight = False

    def record_failure(self) -> None:
        now = self.clock()
        if self.state == BreakerState.HALF_OPEN:
            self._open(now)
            return
        self.failures.append(now)
        while self.failures and now - self.failures[0] > self.window_s:
            self.failures.popleft()
        if len(self.failures) >= self.threshold:
            self._open(now)

    def _open(self, now: float) -> None:
        self.state = BreakerState.OPEN
        self.opened_at = now
        self.probe_in_flight = False

    def snapshot(self) -> dict:
        return {"state": self.state.value, "recent_failures": len(self.failures)}


def backoff_delay(attempt: int, retry_after: float | None = None, base: float = 0.2, cap: float = 2.0) -> float:
    """Exponential backoff with full jitter: random(0, min(cap, base * 2^attempt)).
    A provider's Retry-After is honoured only if it fits under the cap — otherwise we'd rather
    fall back to another provider than make the user wait."""
    if retry_after is not None and retry_after <= cap:
        return retry_after
    return random.uniform(0, min(cap, base * (2 ** attempt)))


class LatencyTracker:
    """Exponentially weighted moving average of latency per model, used by the 'fastest' policy."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.ewma_ms: dict[str, float] = {}

    def observe(self, key: str, ms: float) -> None:
        prev = self.ewma_ms.get(key)
        self.ewma_ms[key] = ms if prev is None else self.alpha * ms + (1 - self.alpha) * prev

    def get(self, key: str, prior: float) -> float:
        return self.ewma_ms.get(key, prior)
