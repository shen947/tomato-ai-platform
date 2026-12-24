-- Prompt registry. A version never changes once created; "live" is only a pointer, which is why
-- promoting or rolling back needs no deploy.
CREATE TABLE IF NOT EXISTS prompts (
    name         TEXT PRIMARY KEY,
    description  TEXT NOT NULL DEFAULT '',
    live_version INTEGER,                    -- NULL until a version is promoted
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS prompt_versions (
    prompt     TEXT NOT NULL REFERENCES prompts(name) ON DELETE CASCADE,
    version    INTEGER NOT NULL,
    messages   JSONB NOT NULL,               -- [{"role": "system", "content": "... {{variable}} ..."}]
    settings   JSONB NOT NULL DEFAULT '{}',  -- defaults for the request: model, temperature, ...
    note       TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (prompt, version)
);

-- Evals.
CREATE TABLE IF NOT EXISTS datasets (
    name        TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT '',
    scorer      TEXT NOT NULL,               -- exact | contains | json
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS dataset_items (
    dataset   TEXT NOT NULL REFERENCES datasets(name) ON DELETE CASCADE,
    item      INTEGER NOT NULL,
    variables JSONB NOT NULL,
    expected  TEXT NOT NULL,
    PRIMARY KEY (dataset, item)
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id          TEXT PRIMARY KEY,
    prompt      TEXT NOT NULL REFERENCES prompts(name) ON DELETE CASCADE,
    versions    INTEGER[] NOT NULL,
    models      TEXT[] NOT NULL,
    dataset     TEXT NOT NULL REFERENCES datasets(name) ON DELETE CASCADE,
    status      TEXT NOT NULL DEFAULT 'queued',  -- queued | running | done | failed
    error       TEXT,
    created_by  TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);
-- The primary key makes a run resumable: a restarted runner skips what is already here.
CREATE TABLE IF NOT EXISTS eval_results (
    run_id     TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    version    INTEGER NOT NULL,
    model      TEXT NOT NULL,
    item       INTEGER NOT NULL,
    output     TEXT,
    correct    BOOLEAN,                      -- NULL if the model gave no answer (see error)
    latency_ms REAL,
    cost_inr   NUMERIC(14, 8),
    tokens     INTEGER,
    request_id TEXT,                         -- leads to the trace
    error      TEXT,
    PRIMARY KEY (run_id, version, model, item)
);

-- Who changed what in the control plane.
CREATE TABLE IF NOT EXISTS audit_log (
    id     BIGSERIAL PRIMARY KEY,
    at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor  TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    detail JSONB NOT NULL DEFAULT '{}'
);

ALTER TABLE teams ADD COLUMN IF NOT EXISTS is_system BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE traces ADD COLUMN IF NOT EXISTS prompt TEXT;              -- "refund-triage@2"
