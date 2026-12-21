"""LLM provider adapters.

Groq and Gemini both expose OpenAI-compatible Chat Completions endpoints, so a single
adapter class talks to both; what differs per provider is the base URL, key and model
catalog. Every failure is normalised into a ProviderError that says whether it is
*retryable* (worth trying again / falling back) — the router relies only on that.
"""
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

# ₹ per 1M tokens (approx. list price in USD x 85). `quality` is our own 1-5 rating used by
# the "quality" policy; `latency_prior_ms` seeds the "fastest" policy until we have live data.
USD_INR = 85.0


@dataclass(frozen=True)
class ModelInfo:
    provider: str
    model: str
    input_inr_per_m: float
    output_inr_per_m: float
    quality: int
    latency_prior_ms: float
    supports_tools: bool = True

    @property
    def qualified_name(self) -> str:
        return f"{self.provider}/{self.model}"

    def cost_inr(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_inr_per_m + completion_tokens * self.output_inr_per_m) / 1_000_000


DEFAULT_CATALOG: list[ModelInfo] = [
    ModelInfo("groq", "llama-3.1-8b-instant", 0.05 * USD_INR, 0.08 * USD_INR, quality=2, latency_prior_ms=400),
    ModelInfo("groq", "llama-3.3-70b-versatile", 0.59 * USD_INR, 0.79 * USD_INR, quality=4, latency_prior_ms=900),
    ModelInfo("gemini", "gemini-2.5-flash-lite", 0.10 * USD_INR, 0.40 * USD_INR, quality=3, latency_prior_ms=800),
    ModelInfo("gemini", "gemini-2.5-flash", 0.30 * USD_INR, 2.50 * USD_INR, quality=5, latency_prior_ms=1500),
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
        """429, 5xx and timeouts/connection errors: same provider may succeed on retry."""
        return self.status is None or self.status == 429 or self.status >= 500

    @property
    def fallback_eligible(self) -> bool:
        """Errors that say "this provider can't serve right now", so another provider should try.
        401/403/404 mean the provider is misconfigured (bad key, model removed) — not the caller's fault.
        A plain 400 is treated as the caller's fault and returned as-is."""
        return self.retryable or self.status in (401, 403, 404)


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers.get("retry-after", ""))
    except ValueError:
        return None


class OpenAICompatProvider:
    def __init__(self, name: str, base_url: str, api_key: str, timeout_s: float = 30.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.name = name
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            # connect fast-fails; read timeout bounds time-to-first-byte and gaps between chunks
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            transport=transport,
        )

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
        await self._raise_for_status(resp)
        return resp.json()

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        """Yields parsed chunk dicts. Raises ProviderError *before the first yield* if the
        provider rejects the request, so the caller can still fall back at that point."""
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        try:
            async with self.client.stream("POST", "chat/completions", json=body) as resp:
                await self._raise_for_status(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    yield json.loads(data)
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
            "groq", "https://api.groq.com/openai/v1", settings.groq_api_key, settings.provider_timeout_s, transport)
    if settings.gemini_api_key:
        providers["gemini"] = OpenAICompatProvider(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai", settings.gemini_api_key,
            settings.provider_timeout_s, transport)
    return providers
