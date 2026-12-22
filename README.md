# Tomato AI Platform

An internal LLM gateway for Tomato's 40 product teams: one OpenAI-compatible API in front of
multiple LLM providers (Groq, Gemini), with routing policies, automatic fallback, a circuit
breaker, budgets, a semantic cache, guardrails, a prompt registry with evals, and async tracing.

Built for India AI Open, Round 2 (AI Engineer, Scale track).

## Quick start (local)

```bash
cp .env.example .env            # add GROQ_API_KEY and GEMINI_API_KEY
pip install -r requirements-dev.txt
# Postgres 16 (+pgvector) and Redis running locally
uvicorn tomato.main:app --reload
```

Call it exactly like OpenAI:

```bash
KEY=$(curl -s -X POST localhost:8000/api/eval/team -H 'content-type: application/json' -d '{}' | jq -r .api_key)
curl localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Every response carries routing headers: `x-tomato-provider`, `x-tomato-model`,
`x-tomato-fallback`, `x-tomato-attempts`, plus `x-tomato-cost-inr`, `x-tomato-redacted`,
`x-tomato-topic-check` and `x-tomato-schema-repaired` where they apply.

| Error | Status | `error.code` |
|---|---|---|
| Requests per minute | 429 + `Retry-After` | `rate_limit_exceeded` |
| Monthly budget used up | 429 | `budget_exceeded` |
| Blocked topic | 400 | `blocked_topic` |
| Output does not match the schema after one repair | 502 | `schema_validation_failed` |
| No provider could answer | 503 | `all_providers_failed` |

### Run tests

```bash
createdb tomato_test
pytest -q
```

Tests use a real Postgres and Redis, and fake Groq/Gemini upstreams (`httpx.MockTransport`), so
fallback, chaos and circuit-breaker behaviour is tested without spending tokens.

## Deploy

`render.yaml` is a Render Blueprint: one free web service and one free Redis. Postgres comes from
Neon. Design and trade-offs: [ARCHITECTURE.md](ARCHITECTURE.md).

## Required contract

| Endpoint | Status |
|---|---|
| `POST /v1/chat/completions`: OpenAI-compatible, `stream: true`, `tools` | ✅ |
| `Authorization: Bearer <team key>` | ✅ |
| `X-Tomato-Chaos: fail-provider=<name>` (also `a,b` lists) | ✅ |
| `POST /api/eval/team` → `{"api_key"}` (accepts `rpm`, `budget_inr`, `blocked_topics`) | ✅ creates a team with enforced limits |
| `GET /api/eval/providers` → `{"providers": [...]}` | ✅ |
| `"model": "auto"` / unknown model → the team's routing policy | ✅ |

## Feature status

✅ = tested against fake providers and checked on the live deployment with real models.

Live: https://tomato-ai-platform-3y9b.onrender.com

| ID | Feature | Status |
|---|---|---|
| M1 | Gateway: SSE streaming, tool calls, 2 providers, per-team keys | ✅ |
| M2 | Routing policies (cheapest / fastest / quality), retries + backoff, fallback on 429/5xx/timeout, circuit breaker | ✅ |
| M3 | Budgets (tokens + ₹) and per-key RPM, usage ledger, `GET /v1/usage` | ✅ |
| M4 | Semantic cache | ⏳ |
| M5 | Guardrails: PII redaction (provider and logs), blocked topics, JSON-schema repair | ✅ |
| M6 | Prompt registry and evals | ⏳ |
| M7 | Async traces and dashboard | ⏳ |
| M8 | Refund agent | ⏳ |
| G1–G3, bonus | Admin UI, load test, shadow traffic, MCP | ⏳ |

## Test logins

To be added with the admin UI.

## AI usage log

| Date | Tool | What it did | My part |
|---|---|---|---|
| 21 Dec | Claude | Read the brief, proposed the stack, wrote the gateway, router, circuit breaker and tests | Chose Python/FastAPI, the providers and the hosting |
| 22 Dec | Claude | Reviewed the Day 1 design at my request, fixed what it found, wrote budgets, guardrails and tests | Asked for the design review before building further |
