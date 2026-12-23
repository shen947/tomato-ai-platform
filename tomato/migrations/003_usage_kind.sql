ALTER TABLE usage_ledger ADD COLUMN IF NOT EXISTS kind TEXT NOT NULL DEFAULT 'chat';
-- 'chat' counts towards the team's budget; the others are the platform's own
-- calls: 'guardrail' (topic check), 'embedding' and 'cache_judge'.
