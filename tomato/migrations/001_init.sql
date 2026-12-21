-- Control plane: teams, their API keys and routing policy.
CREATE TABLE IF NOT EXISTS teams (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    -- cheapest | fastest | quality : how "model": "auto" (or an unknown model) is routed
    routing_policy  TEXT NOT NULL DEFAULT 'cheapest',
    rpm_limit       INTEGER,            -- requests per minute, per key (NULL = default)
    budget_inr      NUMERIC(12, 4),     -- monthly ₹ budget (NULL = unlimited)
    token_budget    BIGINT,             -- monthly token budget (NULL = unlimited)
    blocked_topics  TEXT[] NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS api_keys (
    id          TEXT PRIMARY KEY,
    team_id     TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    -- We store only a SHA-256 hash of the key; the plain key is shown once at creation.
    key_hash    TEXT NOT NULL UNIQUE,
    key_prefix  TEXT NOT NULL,          -- first chars, so admins can recognise a key
    revoked     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
