# Phase 7 — Production acceptance, 2026-12-07

Decision: **NO-GO for production until external integration gates pass.** Local regression evidence: 18 passed (SQLite, mocked publisher/provider and in-memory Celery routing). Single Alembic head o6p7q8r9s0t1; migration execution not verified. No live data modified.

## HLD
Next.js client -> FastAPI routers -> service/repository layer -> PostgreSQL. Redis carries Celery jobs; transactional outbox bridges database commit and broker publication. Separate paper, Dojo, maintenance, indexing, growth and backup queues support isolation. Paper worker calls bounded LLM transport and stores evidence/artifacts; judge runs in external sandbox. R2 holds documents; vector index supplies optional search. API processes should be stateless; Beat singleton.

## LLD
TaskRepository owns guarded status transitions: pending -> running -> completed/failed; running -> retrying -> running. Terminal state cannot be overwritten. Task and outbox created in one transaction; publisher failure leaves pending row; duplicate delivery is rejected by atomic claim. Paper catalogue uses visibility predicates and a deterministic page order. Provider transport captures usage and prompt hashes, not raw prompt bodies. Schema gate checks Alembic revision and model table/column presence.

## Acceptance gates
| Gate | Evidence / requirement | Status |
|---|---|---|
| Local regression | 18 tests passed | PASS |
| Migration graph | Single head | PASS (graph only) |
| Broker interruption | Mocked failure and retry | PASS (isolated) |
| Concurrent claim | 100 attempts, one winner | PASS (SQLite) |
| PostgreSQL migration | Empty and sanitized snapshot, full upgrade/schema gate | BLOCKED |
| Real Redis/Celery | Queue routing, restart, worker death and redelivery | PENDING |
| API security | Authentication, ownership, SSE, rate limits, admin access | PENDING full suite |
| AI extraction | Real representative papers, evidence and generated code validation | PENDING |
| Coding judge | Sandbox integration, hidden cases and timeout | PENDING |
| Load | Staging p95/p99, throughput, error rate and queue lag | PENDING |
| Backup/restore | Isolated restore and measured RPO/RTO | PENDING |

## Release checklist
Provision staging with isolated DB/Redis and test-only provider credentials; run CI against exact revision; migrate once; deploy all-queue workers before routing producers; verify separate worker groups and singleton Beat; run real extraction/judge smoke tests and load scenarios; restore backup; review results and approve release. Never stamp around migration errors. Roll back app only if schema remains compatible; otherwise forward-fix. Remaining design risks: request idempotency, distributed AI reservations, worker leases and atomic grading; no production-ready claim without evidence.

## Follow-up acceptance evidence
19 isolated tests passed, one PostgreSQL integration test skipped (no disposable CI service available locally). CI now runs an opt-in 100-attempt concurrent claim against the migrated PostgreSQL 16 service, restricted to the loopback p2c_ci database. Duplicate confirmation identity and rollback were verified in SQLite; endpoint-level replay and concurrent quota reservation require staging testing. Current Alembic head: p7q8r9s0t1u2. TypeScript verification remains blocked by unexpected external telemetry; no workaround attempted. Production remains NO-GO until external acceptance checks pass.
