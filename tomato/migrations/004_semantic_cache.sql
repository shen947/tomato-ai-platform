CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE teams ADD COLUMN IF NOT EXISTS cache_enabled BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE teams ADD COLUMN IF NOT EXISTS cache_threshold REAL;      -- NULL = platform default
ALTER TABLE teams ADD COLUMN IF NOT EXISTS cache_ttl_s INTEGER;       -- NULL = platform default

CREATE TABLE IF NOT EXISTS semantic_cache (
    id            BIGSERIAL PRIMARY KEY,
    team_id       TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    -- everything except the last question: system prompt, earlier turns, model, settings
    context_hash  TEXT NOT NULL,
    question      TEXT NOT NULL,
    question_hash TEXT NOT NULL,
    embedding     VECTOR(768),              -- NULL if embeddings were down: exact matches only
    answer        JSONB NOT NULL,
    hits          INTEGER NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ NOT NULL,
    -- Also the lookup index. There is no vector index on purpose: a search only ever covers one
    -- team and one context, so it scans few rows, exactly, and can never return another team's.
    UNIQUE (team_id, context_hash, question_hash)
);
CREATE INDEX IF NOT EXISTS semantic_cache_expiry ON semantic_cache (expires_at);
