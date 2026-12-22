ALTER TABLE usage_ledger ADD COLUMN IF NOT EXISTS kind TEXT NOT NULL DEFAULT 'chat';
-- 'chat' counts towards the team's budget; 'guardrail' is the platform's own topic check.
