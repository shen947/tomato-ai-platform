-- Shadow traffic: a share of a team's requests is also sent to a candidate model.
ALTER TABLE teams ADD COLUMN IF NOT EXISTS shadow_model TEXT;      -- "provider/model"; NULL = off
ALTER TABLE teams ADD COLUMN IF NOT EXISTS shadow_percent INTEGER NOT NULL DEFAULT 100;

CREATE TABLE IF NOT EXISTS shadow_results (
    request_id       TEXT PRIMARY KEY,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    team_id          TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    primary_model    TEXT NOT NULL,
    candidate_model  TEXT NOT NULL,
    primary_ms       REAL NOT NULL,
    primary_cost_inr NUMERIC(14, 8) NOT NULL,
    candidate_ms     REAL,
    candidate_cost_inr NUMERIC(14, 8),
    similarity       REAL,        -- of the two texts, by embedding; NULL if one has no text
    same_tools       BOOLEAN,     -- same functions and arguments; NULL if neither called one
    valid_json       BOOLEAN,     -- fits the requested schema; NULL if none was requested
    error            TEXT,
    primary_text     TEXT NOT NULL DEFAULT '',   -- redacted previews
    candidate_text   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS shadow_results_team ON shadow_results (team_id, created_at DESC);
