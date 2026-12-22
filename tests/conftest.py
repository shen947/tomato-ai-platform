"""Test harness: real Postgres (TEST_DATABASE_URL) + fake Groq/Gemini upstreams via
httpx.MockTransport, so routing, fallback and the circuit breaker are tested end to end
without spending real tokens."""
import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from tomato.config import Settings
from tomato.main import create_app

HOST_TO_PROVIDER = {"api.groq.com": "groq", "generativelanguage.googleapis.com": "gemini"}


class FakeUpstream:
    """Scriptable providers. `script[provider]` is a list of statuses consumed per call;
    when empty the provider answers 200."""

    def __init__(self):
        self.script: dict[str, list[int]] = {"groq": [], "gemini": []}
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, dict]] = []
        self.replies: list[str] = []      # texts to answer with, in order (then the default)
        self.blocked_topic: str | None = None  # what the topic classifier answers

    def handler(self, request: httpx.Request) -> httpx.Response:
        provider = HOST_TO_PROVIDER[request.url.host]
        body = json.loads(request.content)
        self.calls.append((provider, body))
        status = self.script[provider].pop(0) if self.script[provider] else 200
        if status != 200:
            return httpx.Response(status, json={"error": {"message": f"{provider} says {status}"}})
        text = self.replies.pop(0) if self.replies else f"hello from {provider}"
        if "content filter" in str(body["messages"][0].get("content")):
            text = json.dumps({"topic": self.blocked_topic})
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        if body.get("tools"):
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": body["tools"][0]["function"]["name"], "arguments": "{\"order_id\": \"42\"}"}}]}
        else:
            message = {"role": "assistant", "content": text}
        if body.get("stream"):
            chunks = [
                {"id": "c1", "object": "chat.completion.chunk", "model": body["model"],
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello "}}]},
                {"id": "c1", "object": "chat.completion.chunk", "model": body["model"],
                 "choices": [{"index": 0, "delta": {"content": f"from {provider}"}, "finish_reason": "stop"}]},
                {"id": "c1", "object": "chat.completion.chunk", "model": body["model"], "choices": [], "usage": usage},
            ]
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, headers=self.headers, json={
            "id": "cmpl-1", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if body.get("tools") else "stop"}],
            "usage": usage})


@pytest.fixture
def upstream():
    return FakeUpstream()


@pytest.fixture
def client(upstream):
    settings = Settings(
        database_url=os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@localhost:5432/tomato_test"),
        redis_url=os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15"),
        groq_api_key="test-groq", gemini_api_key="test-gemini",
        enable_eval_hooks=True, breaker_failure_threshold=3, breaker_cooldown_s=60,
    )
    app = create_app(settings, transport=httpx.MockTransport(upstream.handler))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def api_key(client):
    return client.post("/api/eval/team", json={}).json()["api_key"]


def auth(key, **extra):
    return {"Authorization": f"Bearer {key}", **extra}
