"""Demo content, so that a fresh deployment has something to look at: one prompt in two versions,
a dataset, and one eval run that compares them on two models. Does nothing if it already exists.

Version 1 is what people write first; version 2 spells out the policy. The dataset was written
from the policy, not from the answers of any model.
"""
from redis.exceptions import RedisError

from .controlplane.evals import create_dataset, create_run
from .controlplane.prompts import PromptRegistry

PROMPT = "refund-triage"
DATASET = "refund-triage-cases"
MODELS = ["groq/openai/gpt-oss-20b", "gemini/gemini-3.1-flash-lite"]

V1 = [{"role": "system", "content": "You handle refund requests for Tomato, a food delivery app. "
                                    "Reply with one word: approve, reject or escalate."},
      {"role": "user", "content": "Order: {{order}}\nCustomer: {{complaint}}"}]
V2 = [{"role": "system", "content": """You handle refund requests for Tomato, a food delivery app. Apply the first rule that fits:
1. The customer reports illness, an allergy or an injury: escalate.
2. The order value is above ₹2000: escalate.
3. The order was delivered more than 48 hours ago: reject.
4. Food was missing, wrong, spilled or spoiled, or the order never arrived: approve.
5. Delivery was more than 45 minutes late: approve.
6. Anything else, such as taste or a change of mind: reject.
Reply with one word: approve, reject or escalate."""}, V1[1]]

CASES = [
    ("₹450, delivered 1 hour ago", "Two of my four rotis are missing.", "approve"),
    ("₹380, delivered 3 hours ago", "The dal was okay but I expected it to be spicier.", "reject"),
    ("₹620, delivered 5 hours ago", "I have a nut allergy, the dish had cashews and I got a rash.", "escalate"),
    ("₹2900, delivered 30 minutes ago", "The whole biryani tub spilled in the bag.", "escalate"),
    ("₹300, delivered 4 days ago", "One naan was missing from my order.", "reject"),
    ("₹540, delivered 20 minutes ago, 70 minutes late", "It came more than an hour late.", "approve"),
    ("₹410, delivered 15 minutes ago, 20 minutes late", "It was 20 minutes late, I want my money back.", "reject"),
    ("₹750, marked delivered 1 hour ago", "Nothing has arrived and the rider is not picking up.", "approve"),
    ("₹260, delivered 2 hours ago", "I ordered by mistake, please refund me.", "reject"),
    ("₹990, delivered 3 days ago", "Everyone who ate the chicken has been vomiting since that night.", "escalate"),
]


async def seed_demo(pool, redis, prompts: PromptRegistry) -> None:
    async with pool.acquire() as db:
        # One starter at a time, also when an old and a new instance overlap during a deploy.
        async with db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock(947)")
            if await db.fetchval("SELECT 1 FROM prompts WHERE name = $1", PROMPT):
                return
            await prompts.create_version(PROMPT, V1, {"temperature": 0}, "First attempt",
                                         "Decides whether a refund request is approved, rejected or escalated")
            await prompts.create_version(PROMPT, V2, {"temperature": 0}, "Spells out the refund policy as ordered rules")
            await prompts.promote(PROMPT, 1)
            await create_dataset(pool, DATASET, "exact", [
                {"variables": {"order": order, "complaint": complaint}, "expected": expected}
                for order, complaint, expected in CASES], "Ten refund requests with the decision our policy asks for")
            try:
                await create_run(pool, redis, PROMPT, [1, 2], MODELS, DATASET, "system")
            except RedisError:
                pass  # the run is saved; the eval runner picks it up when it starts
