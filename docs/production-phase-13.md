# Phase 13 - Dojo idempotency and recovery

- Account-scoped Idempotency-Key with payload fingerprint and conflict detection.
- Durable outbox for asynchronous and keyed synchronous submissions, lease fencing, bounded recovery and atomic grading completion.
- Broker messages carry task IDs only for new Dojo jobs. Terminal outbox payloads are scrubbed.
- Editor preserves the same request key after transport failure, rotates it for changed code or a completed attempt, prevents overlapping actions and retains the key during authentication refresh. CORS permits this header even with a custom header list.
- PostgreSQL regression: 25 passed, including 24 concurrent duplicate requests and 24 concurrent worker deliveries after lease recovery; one submission and one solve XP event.
- Backend lint and diff checks passed. PostgreSQL CI job updated.
- Frontend regression tests authored; Vitest execution blocked by external telemetry connection rejection. Browser E2E and live sandbox grading not verified. Key persistence is limited to the mounted editor; page reload creates a new key. Older API clients omitting the header are not deduplicated.
- No new migration required. Recovery needs Celery worker and Beat running.
