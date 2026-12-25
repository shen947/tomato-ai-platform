-- Reference app: refund agent on a mock orders database. Ages are stored as "minutes ago" instead
-- of timestamps, so the sample orders do not grow too old for a refund.
CREATE TABLE IF NOT EXISTS mock_orders (
    id                    TEXT PRIMARY KEY,
    customer              TEXT NOT NULL,
    restaurant            TEXT NOT NULL,
    items                 JSONB NOT NULL,          -- [{"name": "...", "price_inr": 120}]
    total_inr             INTEGER NOT NULL,
    status                TEXT NOT NULL,           -- delivered | on_the_way
    delivered_minutes_ago INTEGER,
    minutes_late          INTEGER NOT NULL DEFAULT 0,
    already_refunded_inr  INTEGER NOT NULL DEFAULT 0
);
INSERT INTO mock_orders VALUES
  ('48213', 'Priya', 'Dilli Dhaba',    '[{"name": "Paneer butter masala", "price_inr": 260}, {"name": "Garlic naan (2)", "price_inr": 120}, {"name": "Jeera rice", "price_inr": 140}]', 520, 'delivered', 50, 5, 0),
  ('48190', 'Priya', 'Pizza Point',    '[{"name": "Farmhouse pizza", "price_inr": 450}, {"name": "Garlic bread", "price_inr": 150}]', 600, 'delivered', 25, 70, 0),
  ('47955', 'Priya', 'Green Bowl',     '[{"name": "Quinoa salad", "price_inr": 320}]', 320, 'delivered', 5760, 0, 0),
  ('48201', 'Priya', 'Biryani House',  '[{"name": "Party biryani tub", "price_inr": 2600}, {"name": "Raita", "price_inr": 300}]', 2900, 'delivered', 90, 10, 0),
  ('48102', 'Priya', 'Sweet Corner',   '[{"name": "Gulab jamun (6)", "price_inr": 240}]', 240, 'delivered', 300, 0, 240),
  ('48230', 'Priya', 'South Express',  '[{"name": "Masala dosa", "price_inr": 140}, {"name": "Filter coffee", "price_inr": 60}]', 200, 'on_the_way', NULL, 15, 0),
  ('48222', 'Rahul', 'Dilli Dhaba',    '[{"name": "Dal makhani", "price_inr": 240}]', 240, 'delivered', 40, 0, 0)
ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS agent_sessions (
    id         TEXT PRIMARY KEY,
    customer   TEXT NOT NULL,
    messages   JSONB NOT NULL DEFAULT '[]',
    turns      INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- What the agent did. Refunds belong to a session, so that every visitor starts with fresh orders.
CREATE TABLE IF NOT EXISTS agent_actions (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES agent_sessions(id) ON DELETE CASCADE,
    order_id   TEXT NOT NULL,
    kind       TEXT NOT NULL,                      -- refund | escalation
    amount_inr INTEGER,
    reason     TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE traces ADD COLUMN IF NOT EXISTS session TEXT;  -- groups the calls of one conversation
CREATE INDEX IF NOT EXISTS traces_session ON traces (session) WHERE session IS NOT NULL;
