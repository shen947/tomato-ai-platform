"""LLM provider adapters.

Groq and Gemini both expose OpenAI-compatible Chat Completions endpoints, so a single
adapter class talks to both; what differs per provider is the base URL, key and model
catalog. Every failure is normalised into a ProviderError that says whether it is
*retryable* (worth trying again / falling back) — the router relies only on that.
"""
import copy
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import date

import httpx

# List prices are in USD per 1M tokens (checked 22 Dec 2026) and converted to ₹ at a fixed rate,
# so that budgets do not drift with the currency market from one day to the next.
USD_INR = 92.5


@dataclass(frozen=True)
class ModelInfo:
    provider: str
    model: str
    input_usd_per_m: float
    output_usd_per_m: float
    quality: int               # our own 1-5 rating, used by the "quality" policy
    latency_prior_ms: float    # seeds the "fastest" policy until we have live measurements
    supports_tools: bool = True
    # Request fields to add unless the caller sets them. All our models "think" first, and
    # thinking is billed as output, so by default we ask for little of it.
    defaults: tuple[tuple[str, str], ...] = (("reasoning_effort", "low"),)
    # Announced price changes: (effective date, input USD, output USD), oldest first.
    price_changes: tuple[tuple[date, float, float], ...] = ()

    @property
    def qualified_name(self) -> str:
        return f"{self.provider}/{self.model}"

    def price_inr(self, on: date | None = None) -> tuple[float, float]:
        """(input, output) in ₹ per 1M tokens on a given day (default: today)."""
        on = on or date.today()
        price_in, price_out = self.input_usd_per_m, self.output_usd_per_m
        for effective, new_in, new_out in self.price_changes:
            if on >= effective:
                price_in, price_out = new_in, new_out
        return price_in * USD_INR, price_out * USD_INR

    def cost_inr(self, prompt_tokens: int, completion_tokens: int, on: date | None = None) -> float:
        price_in, price_out = self.price_inr(on)
        return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


# Free-tier quotas are per MODEL, so several models per provider also means more headroom.
DEFAULT_CATALOG: list[ModelInfo] = [
    ModelInfo("groq", "openai/gpt-oss-20b", 0.075, 0.30, quality=2, latency_prior_ms=500),
    ModelInfo("groq", "openai/gpt-oss-120b", 0.15, 0.60, quality=4, latency_prior_ms=900),
    # Preview model with its own daily quota: the reserve when Gemini is down and both GPT-OSS
    # models are used up. "parsed" keeps its thinking out of the answer text.
    ModelInfo("groq", "qwen/qwen3.8-27b", 0.80, 4.00, quality=3, latency_prior_ms=1200,
              defaults=(("reasoning_format", "parsed"),)),
    ModelInfo("gemini", "gemini-3.1-flash-lite", 0.25, 1.50, quality=2, latency_prior_ms=900),
    ModelInfo("gemini", "gemini-3.5-flash-lite", 0.30, 2.50, quality=3, latency_prior_ms=1000),
    ModelInfo("gemini", "gemini-3.8-flash", 0.75, 3.75, quality=5, latency_prior_ms=1800,
              price_changes=((date(2027, 1, 1), 1.50, 7.50),)),
]


class ProviderError(Exception):
    def __init__(self, provider: str, status: int | None, message: str, retry_after: float | None = None):
        super().__init__(f"[{provider}] {status}: {message}")
        self.provider = provider
        self.status = status  # None = network error / timeout
        self.message = message
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        """429, 5xx and timeouts/connection errors: the same model may succeed on a retry.
        Every other 4xx would fail again in the same way, so it is never retried as is."""
        return self.status is None or self.status == 429 or self.status >= 500

    @property
    def provider_unhealthy(self) -> bool:
        """Counts towards the circuit breaker. 429 does not: it means one model's quota is
        used up, while the provider itself is up (see Router.cooldown_until)."""
        return self.status is None or self.status >= 500


# Gemini 3 signs its tool calls and rejects a replayed call without a signature. After a
# fallback the call may have come from another provider, so there is nothing to replay:
# this is the placeholder Google documents for that case.
GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"


def prepare_messages(provider: str, messages: list[dict]) -> list[dict]:
    """Makes a conversation that started on one provider acceptable to another."""
    messages = copy.deepcopy(messages)
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        msg.pop("reasoning", None)  # Groq returns it; it is not a standard input field
        for i, call in enumerate(msg.get("tool_calls") or []):
            if provider != "gemini":
                call.pop("extra_content", None)
            elif i == 0:  # with parallel calls only the first one carries the signature
                google = call.setdefault("extra_content", {}).setdefault("google", {})
                google.setdefault("thought_signature", GEMINI_SKIP_SIGNATURE)
    return messages


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers.get("retry-after", ""))
    except ValueError:
        return None


class OpenAICompatProvider:
    def __init__(self, name: str, base_url: str, api_key: str, timeout_s: float = 30.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.name = name
        self.quota: dict[str, dict[str, str]] = {}  # model -> daily request quota, if reported
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            # connect fast-fails; read timeout bounds time-to-first-byte and gaps between chunks
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            transport=transport,
        )

    def _note_quota(self, model: str, resp: httpx.Response) -> None:
        """Groq reports the daily request quota with every response; Gemini does not."""
        limit = resp.headers.get("x-ratelimit-limit-requests")
        if limit:
            self.quota[model] = {"requests_per_day": limit,
                                 "remaining": resp.headers.get("x-ratelimit-remaining-requests", "?")}

    async def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            body = (await resp.aread()).decode(errors="replace")[:500]
            raise ProviderError(self.name, resp.status_code, body, _retry_after(resp))

    async def complete(self, body: dict) -> dict:
        try:
            resp = await self.client.post("chat/completions", json=body)
        except httpx.TimeoutException as e:
            raise ProviderError(self.name, None, f"timeout: {e!r}") from e
        except httpx.TransportError as e:
            raise ProviderError(self.name, None, f"network: {e!r}") from e
        self._note_quota(body["model"], resp)
        await self._raise_for_status(resp)
        try:
            return resp.json()
        except ValueError as e:  # e.g. an HTML error page with status 200
            raise ProviderError(self.name, 502, "response was not JSON") from e

    async def embeddings(self, body: dict) -> dict:
        try:
            resp = await self.client.post("embeddings", json=body)
        except httpx.HTTPError as e:
            raise ProviderError(self.name, None, f"network: {e!r}") from e
        await self._raise_for_status(resp)
        try:
            return resp.json()
        except ValueError as e:
            raise ProviderError(self.name, 502, "response was not JSON") from e

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        """Yields parsed chunk dicts. Raises ProviderError *before the first yield* if the
        provider rejects the request, so the caller can still fall back at that point."""
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        try:
            async with self.client.stream("POST", "chat/completions", json=body) as resp:
                self._note_quota(body["model"], resp)
                await self._raise_for_status(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError as e:
                        raise ProviderError(self.name, 502, "stream chunk was not JSON") from e
                    if "error" in chunk and not chunk.get("choices"):
                        raise ProviderError(self.name, 502, str(chunk["error"])[:500])
                    yield chunk
        except httpx.TimeoutException as e:
            raise ProviderError(self.name, None, f"timeout: {e!r}") from e
        except httpx.TransportError as e:
            raise ProviderError(self.name, None, f"network: {e!r}") from e

    async def aclose(self) -> None:
        await self.client.aclose()


def build_providers(settings, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, OpenAICompatProvider]:
    providers: dict[str, OpenAICompatProvider] = {}
    if settings.groq_api_key:
        providers["groq"] = OpenAICompatProvider(
            "groq", settings.groq_base_url, settings.groq_api_key, settings.provider_timeout_s, transport)
    if settings.gemini_api_key:
        providers["gemini"] = OpenAICompatProvider(
            "gemini", settings.gemini_base_url, settings.gemini_api_key,
            settings.provider_timeout_s, transport)
    return providers
