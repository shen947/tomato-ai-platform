# Architecture

Status: Day 2. Sections marked *planned* are designed but not built.

## Request path

```mermaid
flowchart LR
  C[Client] --> A[Auth<br/>30 s key cache]
  A --> P[PII redaction]
  P --> L[Limits<br/>1 Redis script]
  L --> T[Blocked topics<br/>keywords, then small LLM]
  T --> R[Router<br/>policy, breaker, retries]
  R --> G1[Groq]
  R --> G2[Gemini]
  R --> J[JSON-schema check<br/>max. 1 repair]
  J --> S[Settle usage in Redis]
  S --> C
  S -. background .-> DB[(Postgres ledger)]
  S -. planned .-> Q[Queue] -.-> TR[(Trace store)]
```

**The hot path ends when the real usage has been settled in Redis.** Ledger rows are written by
background tasks. Traces will go through a queue (planned, Day 3).

## Data model

| Table | Purpose |
|---|---|
| `teams` | Routing policy, requests per minute, ₹ and token budgets, blocked topics |
| `api_keys` | SHA-256 hash of each key; the plain key is shown once |
| `usage_ledger` | One row per completed request; the source of truth for spend. `kind='guardrail'` rows are the platform's own topic checks and do not count towards a team's budget |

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
3 s (stream) or 6 s (complete answer), and the first answer wins. Cost: the cancelled call may still
be billed by the provider and is not in our ledger. Models requested by name are not hedged.

**One last round ignores open breakers.** If every candidate failed, each is tried once more before
the caller gets a 503. In a full outage this means a few extra calls per request.

**Budgets use reservations.** `spent + reserved < budget` admits a request, and its real cost
replaces the reservation afterwards. A burst cannot overshoot the budget; the last admitted
request can, because its cost is only known afterwards.

**Redis down: degrade, do not fail.** Requests per minute are counted per process and budgets are
read from Postgres. With several instances the per-minute limit is then looser.

**PII redaction is one-way.** Real values are not put back into the answer. Agents must therefore
look customers up by order ID, not by phone number. Patterns ignore checksums on purpose: hiding a
mistyped ID is harmless, leaking it is not. A bare 10-digit number starting with 6-9 is treated as
a phone number.

**Blocked topics fail open.** If the classifier is unreachable, only the keyword check applies and
the response header says `x-tomato-topic-check: degraded`.

**JSON output is not truly streamed.** It has to be complete to be validated, so with a JSON
`response_format` and `stream: true` the checked answer is sent as a stream at the end.

**Streams can only fall back before the first chunk.** Later failures are reported in the stream.

**Prices** are list prices in USD at a fixed ₹92.5, including the announced rise of
`gemini-3.8-flash` on 1 January 2027. "Thinking" tokens are counted as output.

## What breaks first at 10x traffic

1. Provider quotas (free tier), long before our own code.
2. The single Python process: it relays every stream chunk. Next step: several gateway instances.
3. With several instances, breaker state and quota cooldowns must move to Redis.
4. Ledger inserts, one per request. Next step: batches written by the queue consumer.

## Services

Today one process serves the gateway and the test hooks. Next (Day 3): the trace worker, and later
the eval runner, as separate processes with their own entry points; the free hosting plan runs them
in one container.
