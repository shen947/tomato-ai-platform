"""Request traces, gateway side: collect facts while serving, then hand them to a queue.

emit() never blocks or fails a request: the write to the Redis stream runs in the background,
and if Redis is down the trace is dropped and counted. Postgres is only touched by the worker
(tomato/workers/traces.py), which is a separate process.
"""
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from redis.asyncio import Redis
from redis.exceptions import RedisError

from .guardrails import Redactor
from .router import Attempt
from .usage import Usage

log = logging.getLogger(__name__)
STREAM = "traces"
MAX_QUEUED = 5000  # if the worker is down for long, the oldest traces are dropped, not Redis
PREVIEW_CHARS = 300


@dataclass
class Trace:
    team_id: str
    key_id: str
    policy: str
    requested_model: str | None
    stream: bool
    started: float                      # perf_counter() when the request arrived
    request_id: str = ""
    session: str | None = None          # X-Tomato-Session: one conversation of an app
    prompt: str | None = None           # "name@version" from the prompt registry
    status: int = 200
    error_code: str | None = None
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    cache: str | None = None
    cache_similarity: float | None = None
    cache_rejected_by: str | None = None
    usage: Usage = field(default_factory=Usage)
    cost_inr: float = 0.0
    saved_inr: float = 0.0
    first_byte_ms: float | None = None
    # Time spent waiting for models, by purpose. All of it is taken out of the overhead.
    model_ms: float = 0.0
    topic_check_ms: float = 0.0
    embed_ms: float = 0.0
    judge_ms: float = 0.0
    attempts: list[Attempt] = field(default_factory=list)
    redacted: dict[str, int] = field(default_factory=dict)
    topic_check: str | None = None
    schema_repaired: bool | None = None
    input_preview: str = ""             # taken after redaction
    output_preview: str = ""
    handed_over: bool = False           # a stream finishes its own trace
    client_gone: bool = False

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    @property
    def outcome(self) -> str:
        if self.client_gone:
            return "client_gone"
        if self.error_code == "blocked_topic":
            return "blocked"
        if self.status == 429:
            return "limited"
        if self.status >= 500 or self.error_code == "stream_interrupted":
            return "error"
        return "caller_error" if self.status >= 400 else "ok"

    def to_event(self) -> dict:
        latency = self.elapsed_ms()
        first_byte = self.first_byte_ms if self.first_byte_ms is not None else latency
        waiting = self.model_ms + self.topic_check_ms + self.embed_ms + self.judge_ms
        started_at = datetime.fromtimestamp(time.time() - latency / 1000, timezone.utc)
        return {
            "request_id": self.request_id, "started_at": started_at.isoformat(), "team_id": self.team_id,
            "key_id": self.key_id, "outcome": self.outcome, "status": self.status, "error_code": self.error_code,
            "requested_model": str(self.requested_model or "auto")[:200], "policy": self.policy,
            "provider": self.provider, "prompt": self.prompt, "session": self.session, "model": self.model, "stream": self.stream, "fallback": self.fallback,
            "cache": self.cache, "cache_similarity": self.cache_similarity,
            "prompt_tokens": self.usage.prompt_tokens, "completion_tokens": self.usage.completion_tokens,
            "cost_inr": round(self.cost_inr, 8), "saved_inr": round(self.saved_inr, 8),
            "latency_ms": round(latency, 1), "first_byte_ms": round(first_byte, 1),
            "overhead_ms": round(max(0.0, first_byte - waiting), 1),
            "detail": {
                "attempts": [asdict(a) for a in self.attempts],
                "timings_ms": {"model": round(self.model_ms, 1), "topic_check": round(self.topic_check_ms, 1),
                               "embedding": round(self.embed_ms, 1), "cache_judge": round(self.judge_ms, 1)},
                "redacted": self.redacted, "topic_check": self.topic_check, "cache_rejected_by": self.cache_rejected_by,
                "schema_repaired": self.schema_repaired, "usage_estimated": self.usage.estimated,
                "input": self.input_preview[-PREVIEW_CHARS:],
                # the model can make up a phone number, so its text is redacted as well
                "output": Redactor().text(self.output_preview[:PREVIEW_CHARS * 2])[:PREVIEW_CHARS]}}


class Tracer:
    def __init__(self, redis: Redis, spawn):
        self.redis = redis
        self.spawn = spawn  # Ledger.spawn: background tasks that shutdown waits for
        self.dropped = 0

    def emit(self, trace: Trace) -> None:
        self.spawn(self._send(trace.to_event()))

    async def _send(self, event: dict) -> None:
        try:
            await self.redis.xadd(STREAM, {"event": json.dumps(event, ensure_ascii=False)},
                                  maxlen=MAX_QUEUED, approximate=True)
        except RedisError as e:
            self.dropped += 1
            log.warning("trace %s dropped (%d so far): %s", event["request_id"], self.dropped, e)
