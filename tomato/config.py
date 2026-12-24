"""All runtime settings come from environment variables (see .env.example).

Nothing secret is ever hard-coded: provider keys and DB URLs are read here once
at startup and passed to the parts that need them.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres@localhost:5432/tomato"
    redis_url: str = "redis://localhost:6379/0"

    # Real LLM providers (both expose OpenAI-compatible endpoints).
    groq_api_key: str = ""
    gemini_api_key: str = ""
    # Overridable so that load tests can point the gateway at a local fake provider.
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    # Test hooks the organisers' automated tests call (/api/eval/*).
    enable_eval_hooks: bool = False
    # Admin token protecting the control-plane API and admin UI.
    admin_token: str = "change-me"
    # Lets anyone read metrics and trace metadata (never prompts). For the demo deployment.
    public_dashboard: bool = False
    # Adds a "Continue as judge" button to /admin (what a judge may do: controlplane/admin.py).
    judge_access: bool = False
    # Creates a sample prompt, dataset and eval run in an empty database (seed.py).
    seed_demo: bool = False

    # Requests per minute per key, for teams that have no limit of their own.
    default_rpm: int = 600

    # Semantic cache defaults; teams can override threshold and TTL.
    cache_threshold: float = 0.78         # similar enough to consider
    cache_auto_accept: float = 0.90       # similar enough to serve without asking the judge
    cache_ttl_s: int = 86400
    cache_db_timeout_s: float = 0.8       # slower than this and we go to the model instead
    embedding_timeout_s: float = 2.0

    # Where the eval runner finds the gateway. Empty = same machine, port $PORT.
    gateway_url: str = ""

    # Set by Render itself; turns on the daytime keep-alive (see keepalive.py).
    render_external_url: str = ""

    # Resilience knobs.
    provider_timeout_s: float = 20.0      # one attempt (for a stream: until its first chunk)
    request_deadline_s: float = 45.0      # all retries and fallbacks together
    hedge_after_s: float = 6.0            # no complete answer yet: start the next model alongside
    hedge_stream_after_s: float = 3.0     # same for streams, which should start quickly
    max_parallel_attempts: int = 3
    max_attempts_per_model: int = 2
    breaker_failure_threshold: int = 5
    breaker_window_s: float = 30.0
    breaker_cooldown_s: float = 20.0
    quota_cooldown_s: float = 15.0        # after a 429 that carries no Retry-After

    # How long an API-key lookup is cached in process (keeps Postgres off the hot path).
    key_cache_ttl_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
