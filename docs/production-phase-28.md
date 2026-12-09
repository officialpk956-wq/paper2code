# Phase 28 — Deployment safety and release engineering

Production CD remains opt-in and requires successful staging journey and capacity checks. Capture the current healthy release before invoking the deployment webhook; fail closed if its identity cannot be established. After deployment require three consecutive matching release SHA/channel, API readiness and Celery readiness samples. Store prior and post-deploy JSON evidence even on failure. P2C_PRODUCTION_URL is required. First deployment or legacy releases without identity need a separate explicitly approved bootstrap; this pipeline must not assume an unknown release is safe.

Migration changes between the prior and candidate revision require P2C_MIGRATION_APPROVED_SHA to match the candidate exactly. Review expand/contract compatibility with the old API and worker versions, test on a sanitized restored snapshot, verify lock duration, backup freshness and reversibility before setting this environment variable. Approval is an operator attestation, not automatic proof of schema compatibility. Full Git history is required; absent prior commits fail closed. Do not run destructive migrations alongside mixed-version processes. Run migrations once under a dedicated release process, not at each worker startup.

Docker API shutdown uses SIGTERM and bounded 25s Uvicorn graceful shutdown; local Compose allows 40s for API and 2m for Celery worker. Worker warm shutdown may exceed this budget for long tasks; existing task redelivery/fencing protects supported durable jobs, but does not guarantee exactly-once external side effects. Fly runtime settings remain unverified; configure provider termination signal and grace period before release.

## Rollback runbook
1. Stop promotion and record failed candidate, previous known-good SHA, deployment and migration history. Do not purge queues.
2. Assess whether the previous image can operate against the current database and task payload versions. If incompatible, prefer an approved forward fix or separately approved recovery; never downgrade database automatically.
3. With operator approval use the provider's rollback/redeploy mechanism for the exact previously verified immutable image; verify three consecutive release/ready/worker checks against prior SHA and run smoke journeys.
4. Review duplicate/replayed tasks, outbox age, error rate and recovery. Record timings. The webhook contract currently provides no authenticated rollback operation, so automatic rollback is deliberately not implemented.

## Canary and availability
Use at least two healthy API replicas with capacity headroom and a provider-supported weighted rollout; keep one scheduler active, avoid concurrent schema contract changes, and verify worker protocol compatibility. Start with 5% traffic for 10 minutes, then 25%, then 100% only if error/latency and backlog gates remain healthy. These are proposed starting policy values, not deployed capabilities. A three-sample load-balanced probe does not verify all replicas or demonstrate zero downtime. Actual canary routing, replica rollout, rollback and continuous traffic/shutdown drills require staging infrastructure.

No live deployment or production mutation performed.
