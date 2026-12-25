"""Shadow traffic: asks a candidate model the same thing after the caller already has an answer.

The caller never waits for it, never sees it and does not pay for it. It must not hurt normal
traffic either: only a few shadow calls run at once (more are skipped, not queued), its failures do
not touch the circuit breakers, and it stays away from a provider or model that is in trouble.
"""
import json
import logging
import math
import random
import time
from dataclasses import dataclass

import asyncpg

from .cache import Embedder
from .guardrails import OutputSchema, Redactor, message_text
from .providers import ProviderError
from .router import Router
from .usage import Ledger, Usage, estimate_prompt_tokens, parse_usage

log = logging.getLogger(__name__)
MAX_AT_ONCE = 5
PREVIEW_CHARS = 400


@dataclass
class Primary:
    """What the caller got."""
    request_id: str
    key_id: str
    model: str                 # "provider/model"
    message: dict
    ms: float
    cost_inr: float


def same_tool_calls(a: dict, b: dict) -> bool | None:
    def calls(message: dict) -> list:
        out = []
        for c in message.get("tool_calls") or []:
            try:
                arguments = json.loads(c["function"].get("arguments") or "{}")
            except ValueError:
                arguments = c["function"].get("arguments")
            out.append((c["function"]["name"], json.dumps(arguments, sort_keys=True)))
        return sorted(out)
    first, second = calls(a), calls(b)
    return None if not first and not second else first == second


def cosine(a: list[float], b: list[float]) -> float:
    size = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


class Shadow:
    def __init__(self, pool: asyncpg.Pool, router: Router, embedder: Embedder, ledger: Ledger, dice=random.random):
        self.pool, self.router, self.embedder, self.ledger, self.dice = pool, router, embedder, ledger, dice
        self.running = 0
        self.skipped = 0

    def maybe(self, team, body: dict, schema: OutputSchema | None, primary: Primary) -> None:
        """Decides at once and works in the background."""
        if not team.shadow_model or self.dice() * 100 >= team.shadow_percent:
            return
        candidate = self.router.find_model(team.shadow_model)
        if candidate is None or candidate.qualified_name == primary.model:
            return
        if self.running >= MAX_AT_ONCE or not self.router.healthy(candidate):
            self.skipped += 1
            return
        self.running += 1
        self.ledger.spawn(self._run(team.id, body, schema, primary, candidate))

    async def _run(self, team_id: str, body: dict, schema, primary: Primary, candidate) -> None:
        try:
            message, ms, cost, error = {}, None, None, None
            started = time.perf_counter()
            try:
                data = await self.router.ask_directly(candidate, body)
                ms = (time.perf_counter() - started) * 1000
                usage = parse_usage(data.get("usage")) or Usage(estimate_prompt_tokens(body), 0, estimated=True)
                cost = candidate.cost_inr(usage.prompt_tokens, usage.completion_tokens)
                await self.ledger.insert(primary.request_id + "_shadow", team_id, primary.key_id, candidate.provider,
                                         candidate.model, usage, cost, kind="shadow")
                message = data["choices"][0]["message"]
            except (ProviderError, KeyError, IndexError) as e:
                error = " ".join(str(e).split())[:200]

            valid = None if schema is None or error else not schema.check(data)
            texts = [primary.message.get("content") or "", message.get("content") or ""]
            similarity = None
            if all(t.strip() for t in texts):
                if texts[0].strip() == texts[1].strip():
                    similarity = 1.0
                else:
                    try:
                        vectors, _ = await self.embedder.embed([Redactor().text(t)[:4000] for t in texts])
                        similarity = cosine(*vectors)
                    except ProviderError:
                        pass  # the other measurements still count
            await self.pool.execute(
                """INSERT INTO shadow_results (request_id, team_id, primary_model, candidate_model, primary_ms, primary_cost_inr,
                       candidate_ms, candidate_cost_inr, similarity, same_tools, valid_json, error, primary_text, candidate_text)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14) ON CONFLICT DO NOTHING""",
                primary.request_id, team_id, primary.model, candidate.qualified_name, primary.ms, round(primary.cost_inr, 8),
                ms, None if cost is None else round(cost, 8), similarity,
                None if error else same_tool_calls(primary.message, message), valid, error,
                self._preview(primary.message), self._preview(message))
        except Exception:  # a comparison is never worth an error anywhere else
            log.exception("shadow call failed")
        finally:
            self.running -= 1

    @staticmethod
    def _preview(message: dict) -> str:
        calls = [f"{c['function']['name']}({c['function'].get('arguments') or ''})" for c in message.get("tool_calls") or []]
        text = message_text({"choices": [{"message": message}]}) or ", ".join(calls)
        return Redactor().text(text[:PREVIEW_CHARS * 2])[:PREVIEW_CHARS].replace("\x00", "")


async def report(pool: asyncpg.Pool, days: int = 7) -> list[dict]:
    """One line per team, model in use and candidate."""
    rows = await pool.fetch(
        """SELECT s.team_id, t.name AS team, t.created_by, primary_model, candidate_model, count(*) AS requests, count(error) AS failed,
                  percentile_cont(0.5)  WITHIN GROUP (ORDER BY primary_ms) AS primary_p50,
                  percentile_cont(0.95) WITHIN GROUP (ORDER BY primary_ms) AS primary_p95,
                  percentile_cont(0.5)  WITHIN GROUP (ORDER BY candidate_ms) AS candidate_p50,
                  percentile_cont(0.95) WITHIN GROUP (ORDER BY candidate_ms) AS candidate_p95,
                  avg(primary_cost_inr) FILTER (WHERE error IS NULL)::float8 AS primary_cost,
                  avg(candidate_cost_inr)::float8 AS candidate_cost,
                  avg(similarity)::float8 AS similarity, avg(same_tools::int)::float8 AS same_tools,
                  avg(valid_json::int)::float8 AS valid_json, max(s.created_at) AS latest
           FROM shadow_results s JOIN teams t ON t.id = s.team_id
           WHERE s.created_at > now() - make_interval(days => $1)
           GROUP BY s.team_id, t.name, t.created_by, primary_model, candidate_model ORDER BY latest DESC LIMIT 50""", days)
    return [dict(r) for r in rows]
