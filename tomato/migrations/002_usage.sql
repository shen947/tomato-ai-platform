-- One row per completed request: the source of truth for spend. Redis only holds a running
-- total of the current month, which can always be rebuilt from here.
CREATE TABLE IF NOT EXISTS usage_ledger (
    request_id        TEXT PRIMARY KEY,
    team_id           TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    key_id            TEXT NOT NULL,
    provider          TEXT NOT NULL,
    model             TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,       -- includes "thinking" tokens, which are billed
    cost_inr          NUMERIC(14, 8) NOT NULL,
    estimated         BOOLEAN NOT NULL DEFAULT FALSE,  -- provider sent no usage (client hung up)
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS usage_ledger_team_month ON usage_ledger (team_id, created_at);
