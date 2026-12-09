# Phase 14 - Backend capacity and stress testing

## Changes
- Grading snapshots inputs, closes the read transaction before provider calls, and checks problem version again before atomic persistence. Ungraded runs also release DB connections before execution.
- API sandbox admission uses a non-blocking process-local semaphore (DOJO_SYNC_CONCURRENCY, default 8). Saturation returns HTTP 503 with Retry-After: 2; slots release on errors. Celery has separate concurrency limits.
- Example connection budget: DB_POOL_SIZE=4, DB_MAX_OVERFLOW=2, DB_POOL_TIMEOUT=10. Existing runtime defaults are unchanged; configure deployment explicitly.

## Measured local PostgreSQL stress test
- 64 submissions to one account and one problem, 16 concurrent callers, pool size 4, no overflow, 50 ms simulated grader.
- Throughput 15.5 submissions/sec, p50 905.2 ms, p95 1513.1 ms, max 1671.4 ms.
- All persisted, one best submission, 64 solve ledger events, no checked-out connections after completion.
- This intentionally stresses hot-row contention; timings are local service-level measurements, not production HTTP or provider capacity.

## Capacity planning
- Potential database connections = sum over all API, worker and maintenance processes of pool_size + max_overflow. Reserve connections for migrations, backups and administration. Example: 2 API + 3 worker + 1 maintenance process at 4+2 = 36 upper bound. Verify against database max_connections and provider limits before rollout.
- API admission ceiling = API process count x configured sandbox concurrency; worker capacity is separate. Start with low concurrency and observe saturation rates and p95. Scale only against real staging measurements.
- Queue throughput depends on actual provider latency, timeout and quotas. Monitor backlog, oldest pending age, request latency, 503 responses and DB pool saturation.
- Remaining: authenticated HTTP load and soak tests, real sandbox/provider throughput, multi-replica distributed admission, production infrastructure limits, frontend verification (deferred by user).
