# Architecture

Everything described here is built, except the steps called "next step".

## Request path

```mermaid
flowchart LR
  C[Client] --> A[Auth<br/>30 s key cache]
  A --> P[PII redaction]
  P --> L[Limits<br/>1 Redis script]
  L --> T[Blocked topics<br/>keywords, then small LLM]
  T --> K[Semantic cache<br/>pgvector]
  K -- hit --> C
  K -- miss --> R[Router<br/>policy, breaker, retries]
  R --> G1[Groq]
  R --> G2[Gemini]
  R --> J[JSON-schema check<br/>max. 1 repair]
  J --> S[Settle usage in Redis]
  S --> C
  S -. background .-> DB[(Postgres ledger)]
  S -. background .-> Q[Redis stream] -.-> W[Trace worker] -.-> TR[(Traces in Postgres)] --> D[Dashboard]
```

**The hot path ends when the real usage has been settled in Redis.** Ledger rows and new cache
entries are written by background tasks. Traces go to a Redis stream; a separate process stores them.

## Data model

| Table | Purpose |
|---|---|
| `teams` | Routing policy, requests per minute, ₹ and token budgets, blocked topics |
| `api_keys` | SHA-256 hash of each key; the plain key is shown once |
| `prompts`, `prompt_versions` | Prompt templates; `prompts.live_version` is the pointer that a promotion moves |
| `datasets`, `dataset_items`, `eval_runs`, `eval_results` | Eval questions, runs and every single answer |
| `shadow_results` | One row per compared request: time, cost, similarity, tool calls, error |
| `mock_orders`, `agent_sessions`, `agent_actions` | Sample data and conversations of the refund agent |
| `audit_log` | Every change in the control plane, with the role that made it |
| `semantic_cache` | Question, embedding, answer, team, context hash, expiry |
| `traces` | One row per request, including refused ones; kept for 14 days |
| `usage_ledger` | One row per completed request; the source of truth for spend. `kind='guardrail'` and other non-`chat` rows are the platform's own calls (topic checks, embeddings, cache checks) and do not count towards a team's budget |

Redis holds only what can be lost: the per-minute windows, open reservations, and a running
total per team and month that is rebuilt from the ledger when missing.

## Decisions and trade-offs

**Circuit breaker, per provider.** Opens at 5 or more failures (5xx, timeout, network) that are
also at least half of all outcomes within 30 s. After 20 s one probe goes through: success
closes it, failure opens it again. State is per process.

**A 429 does not open the breaker.** Free-tier quotas are per model, so the exhausted model moves
to the back of the queue while the provider's other models stay in use.

**A 400 gets one chance on the other provider.** "Bad key" and "model wrote an invalid tool call"
also arrive as 400. Cost: a genuinely bad request makes one extra call.

**Slow providers are hedged.** Measured on 22 December: Gemini's free tier answered in 0.6-8 s, with
503s and stalls of 20 s in between. For auto-routed requests the next model therefore starts after
3 s, and the first answer wins. Cost: the cancelled call may still
be billed by the provider and is not in our ledger. Models requested by name are not hedged.

**One last round ignores open breakers.** If every candidate failed, each is tried once more before
the caller gets a 503. In a full outage this means a few extra calls per request.

**Budgets use reservations.** `spent + reserved < budget` admits a request, and its real cost
replaces the reservation afterwards. A burst cannot overshoot the budget; the last admitted
request can, because its cost is only known afterwards.

**Redis down: degrade, do not fail.** Requests per minute are counted per process and budgets are
read from Postgres. With several instances the per-minute limit is then looser.

**How the cache avoids a wrong answer.** With real embeddings (gemini-embedding-001, 28 pairs),
questions with the same meaning scored 0.73-0.89 and dangerous lookalikes 0.64-0.92. The ranges
overlap, so no threshold is safe and similarity only nominates a candidate:

1. Never cached: personal data (after redaction, questions about two customers read the same),
   tools, time-sensitive questions, simulated outages.
2. Team, system prompt, earlier turns, model and settings must be identical. Only the last question
   is compared by meaning.
3. Similarity of at least 0.78 (per team), then a check that numbers, IDs, names, negation and
   opposites agree and that no single word was swapped (France/Germany).
4. Below 0.90 a small model must confirm that one answer fits both questions. Any doubt is a miss.

What can still go wrong: a lookalike above 0.90 that differs in a way step 3 does not know. A team
can raise its threshold, empty its cache or bypass it per request. Cost of being careful: a
confirmed hit takes about as long as a short answer; it saves money more than time.

**No vector index.** A search covers one team and one context, so an exact scan is small. An
approximate index with a filter could miss matches. At very large caches this needs partitioning.

**Traces are at least once, and may be dropped.** The worker acknowledges after the commit, and the
primary key ignores duplicates. If Redis is down or 5,000 traces are waiting, traces are lost
before a request is slowed down. Money is not affected: the ledger does not use this queue.

**A prompt version is immutable; "live" is a pointer.** Promotion and rollback are one row update.
Each gateway caches the pointer for 5 s, so with several gateways an old version can answer for up
to 5 s after a promotion. Values are filled in once and never expanded again, so customer text that
contains `{{...}}` cannot reach into the template.

**Evals go through the gateway, without cache and without fallback.** They have a team of their own,
so their cost and traces are visible. An answer that never came counts as "no answer", not as wrong:
an outage must not look like a bad prompt. Results are stored one by one, so a restarted runner
continues where it stopped. Promotion stays a human decision: ten questions show a direction, not
proof.

**Judges get a role, not a password.** Publishing the admin token would let anyone break the demo
while others test it. Sessions are signed cookies (HttpOnly, SameSite=Strict) and changes need a
custom header, which together stop cross-site requests. The admin token cannot be the default one on
a deployed service.

**The refund agent proposes, its tools decide.** `issue_refund` checks ownership, amount, age, earlier
refunds and the ₹2,000 limit itself, so a customer who talks the model into something still gets a
refusal. The agent only reaches models over HTTP through the gateway, with its own team key and a
protected registry prompt. Its calls carry `X-Tomato-Session`, which groups them in the dashboard.

**Shadow traffic must not hurt normal traffic.** It starts after the caller has the answer, at most
five calls run at once (more are skipped, not queued), it avoids a provider in trouble, and its
failures do not count for the circuit breaker. Similar meaning is measured with embeddings: good for
spotting a candidate that answers differently, not proof that its answers are right. Use an eval for
that.

**PII redaction is one-way.** Real values are not put back into the answer. Agents must therefore
look customers up by order ID, not by phone number. Patterns ignore checksums on purpose: hiding a
mistyped ID is harmless, leaking it is not. A bare 10-digit number starting with 6-9 is treated as
a phone number.

**Hindi text.** Devanagari digits count as digits, and a number is found even when Hindi letters touch
it. Ten or more digit words in a row ("नौ आठ सात ...") are hidden too. Names and addresses are not
detected in any language: patterns cannot do that, and a model call would delay every request.

**The MCP server is stateless and read-only.** Each call is one JSON-RPC message, so any instance can
answer it. It uses fixed queries instead of letting a model write SQL, and never returns prompts or
answers.

**Blocked topics fail open.** If the classifier is unreachable, only the keyword check applies and
the response header says `x-tomato-topic-check: degraded`.

**JSON output is not truly streamed.** It has to be complete to be validated, so with a JSON
`response_format` and `stream: true` the checked answer is sent as a stream at the end.

**Streams can only fall back before the first chunk.** Later failures are reported in the stream.

**Prices** are list prices in USD at a fixed ₹92.5, including the announced rise of
`gemini-3.8-flash` on 1 January 2027. "Thinking" tokens are counted as output.

## What broke while building it

| What happened | Cause | Fix |
|---|---|---|
| Requests stalled for up to 20 s | Gemini's free tier hung without an error | A second model starts after 3 s and the first answer wins (`router.py`) |
| A provider stayed locked out | A caller hung up during the breaker's probe, so the probe never ended | The probe slot is released (`resilience.py`) |
| Similarity alone would have served wrong answers | Lookalike questions scored as high as real matches in 28 test pairs | Extra checks, then a small model for unclear cases (`cache.py`) |
| Shutdown hung | Draining background writes could loop forever | The drain ends (`usage.py`) |
| An eval run failed during a deploy | The new instance revoked the key of the old one | Keys overlap, and a refused key is not counted as a wrong answer (`workers/evals.py`) |
| The live link answered 502 | The free host sleeps, and requests from scripts do not wake it | The app calls itself every 5 minutes (`keepalive.py`) |

## What breaks first at 10x traffic

1. Provider quotas (free tier), long before our own code.
2. CPU of the single Python process, because it relays every stream chunk: about 11 ms of CPU per
   request with 60 chunks, so at most some 90 requests per second and core. Next step: several gateway
   instances.
3. With several instances, breaker state and quota cooldowns must move to Redis.
4. Ledger inserts, one per request. Next step: batches written by the queue consumer.

## Services

| Process | Entry point | Talks to |
|---|---|---|
| Gateway, control-plane API, dashboard | `uvicorn tomato.main:app` | Providers, Redis, Postgres |
| Trace worker | `python -m tomato.workers.traces` | Redis, Postgres |
| Refund agent | in the web process, or alone: `uvicorn tomato.agent.api:app` | Gateway (over HTTP, like any app), Postgres |
| Eval runner | `python -m tomato.workers.evals` | Gateway (over HTTP, like any app), Redis, Postgres |

`docker-compose.yml` runs them as separate services. The free hosting plan has no background
workers, so there `start.sh` runs all three in one container (about 190 MB together) and restarts a worker
if it dies.
