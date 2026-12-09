# Phase 2: reliable jobs

Paper tasks and dispatch arguments are committed in one SQL transaction. The API attempts immediate publication, and Celery Beat dispatches pending outbox rows every 30 seconds. Delivery is at-least-once, not exactly-once: SQL conditional updates make concurrent delivery of the same task ID safe. An ambiguous broker failure now returns an accepted pending task rather than a 503. Confirmed storage usage is reserved in the same transaction as task creation.

Paper artifacts and completion are committed atomically; progress commits happen before artifacts are inserted. Worker failures roll back incomplete artifacts. Retryable paper failures transition to retrying with bounded exponential delay. Dojo asynchronous execution rejects duplicate task claims and deliberately does not blindly retry after possible grading side effects.

Production requires shared R2 storage and a valid upload intent. Existing task status and polling endpoints remain compatible; clients may observe retrying. Apply the reviewed Alembic migration n5o6p7q8r9s0 before deployment, following the Phase 1 migration reconciliation procedure. Run Celery Beat with worker connectivity. No live migration was run.

Remaining: HTTP request idempotency for identical uploads, a leased worker heartbeat and recovery after abrupt process loss, transactional notifications and vector indexing, fully atomic Dojo grading, rate limiter consolidation, and PostgreSQL/Redis concurrency and broker crash tests. The outbox does not guarantee recovery of a message acknowledged by Redis and later lost; stale running or retrying tasks are marked failed by the existing cleanup policy.
