from tomato.gateway.resilience import BreakerState, CircuitBreaker, LatencyTracker, backoff_delay


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_breaker_full_cycle():
    clock = Clock()
    b = CircuitBreaker(threshold=3, window_s=10, cooldown_s=5, clock=clock)
    for _ in range(3):
        assert b.allow_request()
        b.record_failure()
    assert b.state == BreakerState.OPEN and not b.allow_request()

    clock.t = 5  # cooldown over -> one probe allowed
    assert b.allow_request() and b.state == BreakerState.HALF_OPEN
    assert not b.allow_request()  # second concurrent probe refused
    b.record_failure()  # probe fails -> open again
    assert b.state == BreakerState.OPEN

    clock.t = 10
    assert b.allow_request()
    b.record_success()  # probe succeeds -> closed
    assert b.state == BreakerState.CLOSED and b.allow_request()


def test_failures_outside_window_do_not_open():
    clock = Clock()
    b = CircuitBreaker(threshold=3, window_s=10, cooldown_s=5, clock=clock)
    for t in (0, 6, 12):  # never 3 failures within 10s
        clock.t = t
        b.record_failure()
    assert b.state == BreakerState.CLOSED


def test_backoff_bounds():
    assert all(0 <= backoff_delay(n) <= 2.0 for n in range(10))
    assert backoff_delay(0, retry_after=1.5) == 1.5
    assert backoff_delay(0, retry_after=30) <= 2.0  # too long a Retry-After -> fall back instead


def test_latency_ewma():
    lt = LatencyTracker(alpha=0.5)
    assert lt.get("m", 100) == 100
    lt.observe("m", 200)
    lt.observe("m", 100)
    assert lt.get("m", 0) == 150


def test_provider_failing_half_the_time_opens():
    b = CircuitBreaker(threshold=3, clock=Clock())
    for _ in range(3):
        b.record_success()
        b.record_failure()
    assert b.state == BreakerState.OPEN


def test_a_few_errors_in_heavy_traffic_do_not_open():
    b = CircuitBreaker(threshold=3, clock=Clock())
    for i in range(100):
        b.record_failure() if i % 20 == 0 else b.record_success()
    assert b.state == BreakerState.CLOSED


def test_late_success_does_not_close_an_open_breaker():
    b = CircuitBreaker(threshold=1, clock=Clock())
    b.record_failure()
    b.record_success()
    assert b.state == BreakerState.OPEN
