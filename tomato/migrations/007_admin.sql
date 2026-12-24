-- Judges may only change what a judge created (see tomato/controlplane/admin.py).
ALTER TABLE teams ADD COLUMN IF NOT EXISTS created_by TEXT NOT NULL DEFAULT 'eval-hook';
UPDATE teams SET created_by = 'system' WHERE is_system AND created_by <> 'system';
-- Only the admin may add versions to a protected prompt or promote it.
ALTER TABLE prompts ADD COLUMN IF NOT EXISTS protected BOOLEAN NOT NULL DEFAULT FALSE;
