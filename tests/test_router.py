"""Router behaviour that is easier to reach without HTTP: hangs, cancellations, dying streams."""
import asyncio
import json
import time
from datetime import date

import pytest

from tomato.config import Settings
from tomato.gateway.providers import DEFAULT_CATALOG, ProviderError, prepare_messages
from tomato.gateway.resilience import BreakerState
from tomato.gateway.router import AllProvidersFailed, Router

BODY = {"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}]}


class StubProvider:
    def __init__(self, name, behave=None):
        self.name, self.behave, self.calls = name, behave, 0

    async def complete(self, body):
        self.calls += 1
        if self.behave:
            await self.behave()
        return {"served_by": self.name}

    async def stream(self, body):
        yield {"n": 1}
        raise ProviderError(self.name, None, "connection lost")

    async def aclose(self):
        pass


def make(groq, gemini, **settings):
    return Router({"groq": groq, "gemini": gemini}, Settings(_env_file=None, **settings))


async def hang():
    await asyncio.sleep(60)


async def fail_500():
    raise ProviderError("groq", 500, "boom")


def test_hung_provider_times_out_and_falls_back():
    async def run():
        r = make(StubProvider("groq", hang), StubProvider("gemini"), provider_timeout_s=0.05, max_attempts_per_model=1)
        return await r.complete(BODY, "cheapest", set())
    data, route = asyncio.run(run())
    assert data["served_by"] == "gemini" and route.fallback


def test_one_deadline_covers_all_retries():
    async def run():
        r = make(StubProvider("groq", hang), StubProvider("gemini", hang), provider_timeout_s=0.1, request_deadline_s=0.25)
        with pytest.raises(AllProvidersFailed):
            await r.complete(BODY, "cheapest", set())
    started = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("how", ["bug", "client_disconnect"])
def test_abandoned_probe_does_not_lock_the_provider_out(how):
    async def bug():
        raise ValueError("unexpected")

    async def run():
        groq = StubProvider("groq", fail_500)
        r = make(groq, StubProvider("gemini"), breaker_failure_threshold=1, breaker_cooldown_s=0, max_attempts_per_model=1)
        await r.complete(BODY, "cheapest", set())
        assert r.breakers["groq"].state == BreakerState.OPEN
        groq.behave = bug if how == "bug" else hang
        probe = asyncio.create_task(r.complete(BODY, "cheapest", set()))
        await asyncio.sleep(0.01)
        probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)
        groq.behave = None  # healthy again
        data, _ = await r.complete(BODY, "cheapest", set())
        assert data["served_by"] == "groq" and r.breakers["groq"].state == BreakerState.CLOSED
    asyncio.run(run())


def test_mid_stream_failure_counts_against_the_breaker():
    async def run():
        r = make(StubProvider("groq"), StubProvider("gemini"))
        chunks, _ = await r.stream(BODY, "cheapest", set())
        with pytest.raises(ProviderError):
            async for _ in chunks:
                pass
        return r.breakers["groq"].snapshot()
    assert asyncio.run(run())["recent_failures"] == 1


def test_tool_conversation_survives_a_provider_switch():
    history = [{"role": "assistant", "reasoning": "...", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}]
    gemini = prepare_messages("gemini", history)[0]["tool_calls"]
    assert gemini[0]["extra_content"]["google"]["thought_signature"] and "extra_content" not in gemini[1]
    assert "extra_content" not in json.dumps(history)  # the caller's messages are not modified

    real = [{"role": "assistant", "tool_calls": [{"id": "a", "extra_content": {"google": {"thought_signature": "sig"}}}]}]
    assert prepare_messages("gemini", real)[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig"
    assert "extra_content" not in json.dumps(prepare_messages("groq", real))


def test_announced_price_rise_applies_from_its_date():
    flash = next(m for m in DEFAULT_CATALOG if m.model == "gemini-3.8-flash")
    before = flash.cost_inr(1_000_000, 0, on=date(2026, 12, 31))
    assert flash.cost_inr(1_000_000, 0, on=date(2027, 1, 1)) == pytest.approx(before * 2)


AUTO = {**BODY, "model": "auto"}


def test_slow_model_is_hedged_and_the_loser_is_cancelled():
    cancelled = []

    async def slow():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def run():
        groq = StubProvider("groq", slow)
        r = make(groq, StubProvider("gemini"), hedge_after_s=0.05)
        # groq has two models, so two walkers hang there before the third reaches gemini
        return await r.complete(AUTO, "cheapest", set())
    started = time.monotonic()
    data, route = asyncio.run(run())
    assert data["served_by"] == "gemini" and time.monotonic() - started < 1
    assert len(cancelled) == 2 and [a.outcome for a in route.attempts].count("abandoned") == 2


def test_model_requested_by_name_is_not_hedged():
    async def slowish():
        await asyncio.sleep(0.2)

    async def run():
        r = make(StubProvider("groq", slowish), StubProvider("gemini"), hedge_after_s=0.02)
        return await r.complete(BODY, "cheapest", set())
    data, route = asyncio.run(run())
    assert data["served_by"] == "groq" and len(route.attempts) == 1


def test_last_round_rescues_a_request_when_the_only_provider_left_was_shaky():
    """What we saw live: Groq off (chaos), Gemini answering 503 several times in a row."""
    async def run():
        gemini = StubProvider("gemini")

        async def shaky():
            if gemini.calls <= 6:  # all three models, both tries
                raise ProviderError("gemini", 503, "overloaded")
        gemini.behave = shaky
        r = make(StubProvider("groq"), gemini, breaker_failure_threshold=5)
        data, _ = await r.complete(AUTO, "cheapest", {"groq"})
        return data, r.breakers["gemini"].state
    data, state = asyncio.run(run())
    assert data["served_by"] == "gemini" and state == BreakerState.OPEN


def test_client_disconnect_cancels_every_walker():
    async def run():
        r = make(StubProvider("groq", hang), StubProvider("gemini", hang), hedge_after_s=0.02)
        request = asyncio.create_task(r.complete(AUTO, "cheapest", set()))
        await asyncio.sleep(0.1)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        return len(asyncio.all_tasks()) - 1
    assert asyncio.run(run()) == 0


def test_model_specific_defaults_yield_to_the_caller():
    r = make(StubProvider("groq"), StubProvider("gemini"))
    oss, qwen = r.find_model("openai/gpt-oss-20b"), r.find_model("qwen/qwen3.8-27b")
    assert r._upstream_body(BODY, oss)["reasoning_effort"] == "low"
    assert r._upstream_body({**BODY, "reasoning_effort": "high"}, oss)["reasoning_effort"] == "high"
    assert "reasoning_effort" not in r._upstream_body(BODY, qwen)
