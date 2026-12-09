# Phase 9 - Distributed AI admission control

- SQL account-row serialization covers estimated daily token budgets and active leases (default four per account). Reservations commit before provider invocation; settlement is idempotent. Unknown usage retains the estimate. Admins bypass the daily budget, not concurrency limits. Anonymous calls are recorded but not account-limited.
- Model-specific shared circuit opens after three consecutive transient failures in the preceding 60 seconds; other models can still be attempted. Scoped fallback attempts receive separate reservations and hidden transport retries are disabled. This rolling breaker does not enforce a single half-open probe across workers.
- Streaming reservations settle on consumption or disconnect, using final usage if available. No fallback is attempted after stream creation. Expiring leases recover abandoned requests but do not guarantee a hard limit if an upstream call continues past its lease.
- Coverage: paper ingestion, paper Q&A, agentic tutor, tutor SSE, personalized learning path, Dojo code review. Deterministic quiz generation unchanged.
- Migration r9s0t1u2v3w4 adds nullable lifecycle fields and lookup indexes. Historical rows remain valid. Estimates are not verified usage, and provider-reported cost may be absent.

Verification: targeted 9 passed; wider isolated regression 26 passed, 1 skipped (PostgreSQL). Alembic reports one head. No production provider calls. PostgreSQL contention, actual streaming provider support, migration rollout, strict distributed half-open probes and durable worker checkpoint leases remain unverified or outstanding. Apply migrations through the release process before starting updated workers.
