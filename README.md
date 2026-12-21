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
`x-tomato-fallback`, `x-tomato-attempts`.

### Run tests

```bash
createdb tomato_test
pytest -q
```

Tests use a real Postgres and fake Groq/Gemini upstreams (`httpx.MockTransport`), so
fallback, chaos and circuit-breaker behaviour is tested without spending tokens.

## Required contract

| Endpoint | Status |
|---|---|
| `POST /v1/chat/completions`: OpenAI-compatible, `stream: true`, `tools` | ✅ |
| `Authorization: Bearer <team key>` | ✅ |
| `X-Tomato-Chaos: fail-provider=<name>` (also `a,b` lists) | ✅ |
| `POST /api/eval/team` → `{"api_key"}` (accepts `rpm`, `budget_inr`, `blocked_topics`) | ✅ creates the team; enforcement lands with M3/M5 |
| `GET /api/eval/providers` → `{"providers": [...]}` | ✅ |
| `"model": "auto"` / unknown model → the team's routing policy | ✅ |

## Feature status

| ID | Feature | Status |
|---|---|---|
| M1 | Gateway: SSE streaming, tool calls, 2 providers, per-team keys | ✅ |
| M2 | Routing policies (cheapest / fastest / quality), retries + backoff, fallback on 429/5xx/timeout, circuit breaker | ✅ |
| M3 | Budgets (tokens + ₹) and per-key RPM | ⏳ |
| M4 | Semantic cache | ⏳ |
| M5 | Guardrails: PII redaction, blocked topics, JSON-schema repair | ⏳ |
| M6 | Prompt registry and evals | ⏳ |
| M7 | Async traces and dashboard | ⏳ |
| M8 | Refund agent | ⏳ |
| G1–G3, bonus | Admin UI, load test, shadow traffic, MCP | ⏳ |

## Test logins

To be added with the admin UI.

## AI usage log

| Date | Tool | What it did | What I checked or changed |
|---|---|---|---|
| 21 Dec | Claude | Read the brief, proposed the stack (FastAPI, Postgres, Redis), and drafted the gateway, router, circuit breaker and tests | Chose Python to match my daily stack; reviewed the fallback order and the decision that chaos failures never trip the real breaker |
