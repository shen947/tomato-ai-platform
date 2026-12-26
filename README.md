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
`x-tomato-topic-check`, `x-tomato-cache` and `x-tomato-schema-repaired` where they apply.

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

## Refund agent

`/agent` is a support chat for a sample customer. The agent looks up orders, refunds, or hands over
to a human, and shows every model and tool call. *See its traces* opens the same calls in the
dashboard, and *Simulate an outage* sends the chaos header with every call. For scripts:

```bash
curl -X POST localhost:8000/api/agent/chat -H 'content-type: application/json' \
  -d '{"message": "The garlic naan is missing from order 48213."}'
```

## Prompts and evals

An app names a prompt instead of sending its text. The live version is used, or the one it asks for:

```json
{"model": "auto", "prompt": {"id": "refund-triage", "variables": {"order": "₹450, ...", "complaint": "..."}}}
```

`x-tomato-prompt: refund-triage@2` in the response, and every trace, say which version answered.
Versions never change once saved. *Make live* in `/admin` moves a pointer, so promoting and rolling
back need no deploy. An eval run asks every question of a dataset once per version and model and
compares accuracy, response time and cost.

`X-Tomato-Fallback: off` pins a request to the model it names. Evals use it, so that an answer from
another model is never counted for the wrong one.

## Shadow traffic

Choose a candidate model for a team in `/admin`, and a share of its requests is also sent there in
the background. Callers only ever get the answer of the model in use and do not pay for the copy.
The *Shadow* tab compares response time, cost, meaning, tool calls and valid JSON.

## MCP server

`/mcp` lets an assistant ask about the platform: spend by team, budgets, health, recent failures,
prompts and evals. It only reads. On the demo it is as open as the dashboard; with
`PUBLIC_DASHBOARD=false` it needs the admin token as Bearer.

```bash
claude mcp add --transport http tomato https://tomato-ai-platform-3y9b.onrender.com/mcp
# then ask: "Which team spent the most yesterday?"
```

## Load test

50 streams open at the same time for 20 seconds, 60 chunks each, against a fake provider with 300 ms
to the first token. "Added" is the time to the first token minus the same time without the gateway.
Gateway, Redis, Postgres, provider and load generator shared a machine with 2 cores (25 December).

| | Added, p50 | Added, p95 | Incomplete |
|---|---|---|---|
| 50 streams, steady (about 33 new requests per second) | 5-7 ms | 8-12 ms | 0 |
| 50 streams, all starting in the same instant | about 0 ms | usually under 20 ms, 59-80 ms in 3 of 15 runs | 0 |
| Gateway held to 10% of a core, 50 streams | 553 ms | 684 ms | 0 |
| Gateway held to 10% of a core, 5 streams | 4 ms | 10 ms | 0 |

The target of 50 ms at p95 is met under steady load on a normal core. When all 50 start in the same
instant it is usually met; the load generator and the provider compete for the same two cores then, so
those numbers jump around. It is **not** met with 50 streams on a tenth
of a core, which is roughly what the free hosting plan gives this demo: requests then wait for the
CPU, but none fail. At 200 streams the test machine itself was the limit.

```bash
uvicorn loadtest.fake_provider:app --port 9100 --log-level warning     # GROQ_BASE_URL=GEMINI_BASE_URL=http://localhost:9100
python -m loadtest.run --gateway http://localhost:8000 --provider http://localhost:9100 --seconds 20
```

## Semantic cache

A repeated question is answered without calling a model. `x-tomato-cache` says what happened:
`hit_exact`, `hit_semantic`, `miss` or `bypass:<reason>`. A hit costs the team nothing; its `usage`
block repeats the numbers of the original answer. Send `X-Tomato-Cache: bypass` to always reach a
model, or `DELETE /v1/cache` to empty your team's cache. Personal data, tools, time-sensitive
questions and requests with the chaos header are never cached.

Teams created through `POST /api/eval/team` **with a `budget_inr`** start with the cache off:
otherwise a budget test that repeats one prompt would never use its budget up.

## Run every service separately

`docker compose up --build` starts the gateway, the trace worker, the eval runner, Postgres and Redis as separate
services (written for this, not yet tried on a machine with Docker).

## Deploy

`render.yaml` is a Render Blueprint: one free web service and one free Redis. Postgres comes from
Neon. The free service would stop after 15 minutes without traffic, so it calls itself every 5 minutes
(`tomato/keepalive.py`). Design and trade-offs: [ARCHITECTURE.md](ARCHITECTURE.md).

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
| M4 | Semantic cache: per team, configurable threshold and TTL, hit rate on the dashboard | ✅ |
| M5 | Guardrails: PII redaction (provider and logs), blocked topics, JSON-schema repair | ✅ |
| M6 | Prompt registry (versions, variables, promotion without a deploy) and evals (versions × models on accuracy, latency, cost) | ✅ |
| M7 | A trace per request through a queue, dashboard with p50/p95, error rate and spend by team | ✅ |
| M8 | Refund agent with tools on a mock orders database, running through the gateway: `/agent` | ✅ |
| G1 | Admin UI for teams, keys, budgets, policies, prompts and evals | ✅ |
| G2 | Load test with 50 concurrent streams: 8-12 ms added at p95 on a normal CPU core | ✅ |
| G3 | Shadow traffic to a candidate model, with a comparison report | ✅ |
| Bonus | MCP server over the platform: "which team spent the most yesterday?" | ✅ |
| Bonus | PII detection in Hindi text | ✅ |
| Bonus | A/B routing | not built |

## Dashboard

`/dashboard` needs no login on the demo deployment (`PUBLIC_DASHBOARD=true`). It shows numbers and
trace metadata; prompt and answer previews need the admin token, even though they are redacted.

## Test logins

Open `/admin` and press **Continue as judge**: no password needed. A judge can look at everything,
create teams, keys, prompts, datasets and eval runs, and change the teams a judge created. Teams of
others and protected prompts stay as they are, and eval runs are limited to 3 a day with 40 calls
each, because the free model quotas are small. The admin signs in with the `ADMIN_TOKEN` of the
deployment. Every change appears under *Activity*.

## AI usage log

| Date | Tool | What it did | My part |
|---|---|---|---|
| 21 Dec | Claude | Read the brief, proposed the stack, wrote the gateway, router, circuit breaker and tests | Chose Python/FastAPI, Groq and Gemini, and a zero-cost setup; created the repository |
| 22 Dec | Claude | Reviewed the Day 1 design at my request, fixed what it found, wrote budgets, guardrails and tests | Asked for a design review before building further, which led to fixes in the breaker and fallback; set up the hosting and API keys, put the app live and approved automatic deploys |
| 23 Dec | Claude | Wrote the semantic cache, tracing, trace worker, dashboard and tests; calibrated the cache with 28 real question pairs | Chose to stay on free tiers instead of paying for higher Groq limits, which shaped the cache and the single container |
| 24 Dec | Claude | Wrote the prompt registry, eval runner, admin API and page, and tests | Kept the work in daily steps and within the free limits, which set the eval size |
| 25 Dec | Claude | Wrote the refund agent, load test, shadow traffic and tests | Kept the project on free hosting, which is why the README shows numbers for a tenth of a core |
| 26 Dec | Claude | Wrote the MCP server, Hindi PII detection, the round-the-clock keep-alive and their tests | Decided to keep the demo awake all day and to submit today |
