# Phase 5 — Release and deployment hardening

## Worker topology

Roll out upgraded all-queue workers before producers start routing to named queues. Existing workers must be restarted with the new config. Drain the legacy `celery` queue before removing its consumer. Run exactly one Beat scheduler. Example production commands (each a separate service, same immutable application image):

| Service | Celery worker options |
|---|---|
| Paper generation | `worker -Q papers --concurrency=1` |
| Coding judge/review | `worker -Q dojo --concurrency=2` |
| Outbox and maintenance | `worker -Q maintenance,celery --concurrency=1` |
| Growth | `worker -Q growth --concurrency=1` |
| Embeddings | `worker -Q indexing --concurrency=1` |
| Backups | `worker -Q backups --concurrency=1` |

Prefix commands with `celery -A backend.celery_app` and append `--loglevel=info`. Existing all-queue workers remain supported but do not provide workload isolation. Set database pool size per process according to total DB connection budget. Only API services should use HTTP probes. For Render configure `/api/health/ready` as the readiness path; `/api/health/live` is a process probe. The legacy `/api/health` retains its previous semantics.

## Release gates

CI now upgrades a disposable PostgreSQL 16 database from empty to head, then verifies schema completeness. A migration failure blocks CI/CD; do not stamp around failures. Review migration SQL and rehearse upgrade against a sanitized staging snapshot before production. Run migration as a single release job before starting new services. Back up first; prefer forward-fixes and test rollback compatibility. Manual CD runs package only; automated webhook uses the successful main push CI SHA. Verify deployed revision with the hosting provider: generic webhooks may ignore SHA. Configure branch protection requiring all CI jobs, disable out-of-band auto-deploy if it bypasses gates.

## Operations and verification checklist

- Provision a compatible `pg_dump`/`pg_restore` client on the backup worker (major version at least the server version). Existing backup code requires R2 credentials; enforce private storage, retention, encryption, alerts and restricted restore access. Do not treat a successful upload as proof of recoverability.
- Restore a backup into an isolated empty staging database, verify row counts and application schema, measure restore duration. Proposed RPO 24 hours / RTO 2 hours; not validated.
- Monitor queue age and depth by queue, outbox backlog, task failure ratio, provider latency/errors, DB pool saturation, disk and backup freshness. Proposed alerts: readiness failure > 2 minutes, oldest outbox item > 2 minutes, no successful backup > 26 hours. Calibrate with real traffic.
- Run staging load tests with synthetic users: concurrent uploads, duplicate task claims, grading, SSE reconnect, worker loss, Redis outage, provider timeouts. Record p50/p95/p99, errors, queue age and resource use. No production load test performed.
- Audit dependency and container vulnerabilities, introduce immutable image digest and lockfile, and validate least-privilege credentials before release.

No live service, migration, backup or load test is executed by these changes. Separate worker services must be provisioned before isolated routing is operational. Full production acceptance remains pending.
