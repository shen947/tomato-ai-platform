"""Circuit breaker, retry backoff and live latency tracking — one breaker per provider.

Circuit breaker states:
  CLOSED    normal. Outcomes of the last `window_s` seconds are remembered. The breaker
            OPENS when there are at least `threshold` failures AND they are at least half of
            all outcomes in the window (so 5 stray errors in 1,000 calls do not open it).
  OPEN      the provider is skipped entirely (no network call) until `cooldown_s` passes.
  HALF_OPEN after the cooldown exactly ONE request is let through as a probe.
            Probe succeeds -> CLOSED (history cleared). Probe fails -> OPEN again.
            Probe never finishes (client hung up) -> release() frees the slot for another.

What counts as a failure: timeouts, network errors and 5xx. A 429 is one model's quota, not
an outage, so it puts that model at the back of the queue instead (Router.cooldown_until).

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
                 min_failure_rate: float = 0.5, clock=time.monotonic):
        self.threshold = threshold
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.min_failure_rate = min_failure_rate
        self.clock = clock
        self.state = BreakerState.CLOSED
        self.outcomes: deque[tuple[float, bool]] = deque()  # (when, succeeded)
        self.opened_at = 0.0
        self.probe_in_flight = False

    def allow_request(self) -> bool:
        if self.state == BreakerState.CLOSED:
            return True
        if self.state == BreakerState.OPEN:
            if self.clock() - self.opened_at < self.cooldown_s:
                return False
            self.state = BreakerState.HALF_OPEN
            self.probe_in_flight = False
        # HALF_OPEN: only one probe at a time
        if self.probe_in_flight:
            return False
        self.probe_in_flight = True
        return True

    def record_success(self) -> None:
        if self.state == BreakerState.HALF_OPEN:
            self.state = BreakerState.CLOSED
            self.outcomes.clear()
            self.probe_in_flight = False
        elif self.state == BreakerState.CLOSED:
            self._remember(True)
        # OPEN: a slow request from before the outage finished; it proves nothing about now.

    def record_failure(self) -> None:
        if self.state == BreakerState.HALF_OPEN:
            self._open()
        elif self.state == BreakerState.CLOSED:
            self._remember(False)
            failures = self._failures()
            if failures >= self.threshold and failures / len(self.outcomes) >= self.min_failure_rate:
                self._open()

    def release(self) -> None:
        """The request ended without telling us anything about the provider's health."""
        if self.state == BreakerState.HALF_OPEN:
            self.probe_in_flight = False

    def _remember(self, ok: bool) -> None:
        now = self.clock()
        self.outcomes.append((now, ok))
        while now - self.outcomes[0][0] > self.window_s:
            self.outcomes.popleft()

    def _failures(self) -> int:
        return sum(1 for _, ok in self.outcomes if not ok)

    def _open(self) -> None:
        self.state = BreakerState.OPEN
        self.opened_at = self.clock()
        self.probe_in_flight = False

    def snapshot(self) -> dict:
        return {"state": self.state.value, "recent_failures": self._failures()}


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
