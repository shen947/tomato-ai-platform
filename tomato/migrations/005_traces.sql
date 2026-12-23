-- One row per request, written only by the trace worker (tomato/workers/traces.py).
-- No foreign keys: a trace that arrives after its team was deleted must not block the queue.
CREATE TABLE IF NOT EXISTS traces (
    request_id        TEXT PRIMARY KEY,
    started_at        TIMESTAMPTZ NOT NULL,
    team_id           TEXT NOT NULL,
    key_id            TEXT NOT NULL,
    outcome           TEXT NOT NULL,        -- ok | limited | blocked | caller_error | error | client_gone
    status            INTEGER NOT NULL,
    error_code        TEXT,
    requested_model   TEXT,
    policy            TEXT,
    provider          TEXT,                 -- NULL if no provider answered
    model             TEXT,
    stream            BOOLEAN NOT NULL,
    fallback          BOOLEAN NOT NULL,
    cache             TEXT,
    cache_similarity  REAL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_inr          NUMERIC(14, 8) NOT NULL,
    saved_inr         NUMERIC(14, 8) NOT NULL,  -- what a cache hit would have cost
    latency_ms        REAL NOT NULL,            -- until the last byte
    first_byte_ms     REAL NOT NULL,
    overhead_ms       REAL NOT NULL,            -- first byte minus time spent waiting for models
    detail            JSONB NOT NULL            -- attempts, timings, guardrails, redacted previews
);
CREATE INDEX IF NOT EXISTS traces_time ON traces (started_at DESC);
CREATE INDEX IF NOT EXISTS traces_team_time ON traces (team_id, started_at DESC);
