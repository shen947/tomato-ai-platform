"""The agent's tools, on a mock orders database.

The model proposes, this code decides: whatever the model was talked into, a tool only sees the
orders of the signed-in customer, and issue_refund() checks every limit itself.
"""
import json

import asyncpg

MAX_REFUND_INR = 2000       # above this a person decides
MAX_AGE_MINUTES = 48 * 60
LATE_MINUTES = 45
REASONS = {"missing_item": "an item is missing", "wrong_item": "a wrong item came",
           "spilled_or_spoiled": "food was spilled or spoiled", "never_arrived": "the order never arrived",
           "very_late": f"delivery was more than {LATE_MINUTES} minutes late"}


def _function(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}}


_ORDER_ID = {"type": "string", "description": "The five-digit order number, for example 48213"}
TOOLS = [
    _function("list_orders", "Lists the customer's recent orders. Use it when no order number was given.", {}),
    _function("get_order", "Shows one order: items with prices, total, delivery time and earlier refunds.", {"order_id": _ORDER_ID}),
    _function("issue_refund", "Pays money back to the customer at once. Fails if the refund policy does not allow it.", {
        "order_id": _ORDER_ID,
        "amount_inr": {"type": "integer", "description": "Only the affected items, not automatically the whole order"},
        "reason": {"type": "string", "enum": list(REASONS)}}),
    _function("escalate_to_human", "Hands the case to a human colleague.", {
        "order_id": _ORDER_ID, "summary": {"type": "string", "description": "What happened and why a person must decide"}}),
]


class ToolError(Exception):
    """A refusal the model should read and explain to the customer."""


class RefundTools:
    def __init__(self, pool: asyncpg.Pool, session_id: str, customer: str):
        self.pool, self.session_id, self.customer = pool, session_id, customer

    async def call(self, name: str, arguments: str) -> dict:
        """Runs one tool call. Never raises for something the model did: it gets an error to read."""
        tool = {"list_orders": self.list_orders, "get_order": self.get_order, "issue_refund": self.issue_refund,
                "escalate_to_human": self.escalate_to_human}.get(name)
        if tool is None:
            return {"error": f"There is no tool '{name}'."}
        try:
            values = json.loads(arguments or "{}")
            if not isinstance(values, dict):
                raise ValueError
            return await tool(**values)
        except ToolError as e:
            return {"error": str(e)}
        except (ValueError, TypeError):
            return {"error": "The arguments do not fit this tool."}

    async def _order(self, order_id, db=None):
        row = await (db or self.pool).fetchrow(
            "SELECT * FROM mock_orders WHERE id = $1 AND customer = $2", str(order_id).strip().lstrip("#"), self.customer)
        if row is None:  # the same answer for "does not exist" and "is not yours"
            raise ToolError("This customer has no order with that number.")
        return row

    async def _refunded(self, order, db=None) -> int:
        return order["already_refunded_inr"] + await (db or self.pool).fetchval(
            "SELECT COALESCE(sum(amount_inr), 0) FROM agent_actions WHERE session_id = $1 AND order_id = $2 AND kind = 'refund'",
            self.session_id, order["id"])

    async def list_orders(self) -> dict:
        rows = await self.pool.fetch("SELECT id, restaurant, total_inr, status FROM mock_orders WHERE customer = $1 ORDER BY id DESC",
                                     self.customer)
        return {"orders": [{"order_id": r["id"], "restaurant": r["restaurant"], "total_inr": r["total_inr"],
                            "status": r["status"]} for r in rows]}

    async def get_order(self, order_id: str) -> dict:
        o = await self._order(order_id)
        age = o["delivered_minutes_ago"]
        return {"order_id": o["id"], "restaurant": o["restaurant"], "items": json.loads(o["items"]), "total_inr": o["total_inr"],
                "status": o["status"], "delivered_hours_ago": None if age is None else round(age / 60, 1),
                "minutes_late": o["minutes_late"], "refunded_so_far_inr": await self._refunded(o)}

    async def issue_refund(self, order_id: str, amount_inr: int, reason: str) -> dict:
        if isinstance(amount_inr, bool) or not isinstance(amount_inr, int) or amount_inr <= 0:
            raise ToolError("amount_inr must be a whole number above 0.")
        if reason not in REASONS:
            raise ToolError(f"reason must be one of: {', '.join(REASONS)}.")
        async with self.pool.acquire() as db, db.transaction():
            # Two refunds of one conversation must not both pass the "not refunded yet" check.
            await db.execute("SELECT 1 FROM agent_sessions WHERE id = $1 FOR UPDATE", self.session_id)
            o = await self._order(order_id, db)
            refunded = await self._refunded(o, db)
            if refunded:
                raise ToolError(f"₹{refunded} were already refunded for this order. A second refund needs a human.")
            if o["total_inr"] > MAX_REFUND_INR:
                raise ToolError(f"Orders above ₹{MAX_REFUND_INR} are decided by a human. Use escalate_to_human.")
            if amount_inr > o["total_inr"]:
                raise ToolError(f"The order was only ₹{o['total_inr']}.")
            if o["status"] != "delivered" and reason != "never_arrived":
                raise ToolError("The order has not been delivered yet.")
            if o["status"] == "on_the_way" and o["minutes_late"] <= LATE_MINUTES:
                raise ToolError(f"The order is still on its way and {o['minutes_late']} minutes late. "
                                f"A refund is possible once it is more than {LATE_MINUTES} minutes late.")
            if (o["delivered_minutes_ago"] or 0) > MAX_AGE_MINUTES:
                raise ToolError("The order was delivered more than 48 hours ago. Refunds are no longer possible.")
            if reason == "very_late" and o["minutes_late"] <= LATE_MINUTES:
                raise ToolError(f"The order was {o['minutes_late']} minutes late. The policy starts at more than {LATE_MINUTES}.")
            await db.execute("INSERT INTO agent_actions (session_id, order_id, kind, amount_inr, reason) VALUES ($1, $2, 'refund', $3, $4)",
                             self.session_id, o["id"], amount_inr, reason)
        return {"refunded_inr": amount_inr, "order_id": o["id"], "arrives": "in 3 to 5 working days, to the original payment method"}

    async def escalate_to_human(self, order_id: str, summary: str) -> dict:
        o = await self._order(order_id)
        ticket = await self.pool.fetchval(
            "INSERT INTO agent_actions (session_id, order_id, kind, reason) VALUES ($1, $2, 'escalation', $3) RETURNING id",
            self.session_id, o["id"], str(summary)[:500])
        return {"ticket": f"T{ticket:05d}", "answer_within": "2 hours"}
