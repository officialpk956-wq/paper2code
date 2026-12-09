# Production Phase 17 — Credential lifecycle and data integrity

- Expired credentials across five authentication tables are eligible only after a 30-day grace period; active and recent credentials are preserved. Audit logs, tasks, papers, submissions and XP records are excluded from the new job.
- Daily 05:30 UTC maintenance job previews at most 500 candidates per table by default. Enable `CREDENTIAL_RETENTION_ENABLED=true` only after reviewing retention requirements and backups. Each execution is a single transaction; failure rolls back all deletes. PostgreSQL uses row locks with SKIP LOCKED. The service is intended for a dedicated session.
- New Alembic revision `u2v3w4x5y6z7` adds five composite expiry/ID indexes; downgrade only removes those indexes. Existing production tables may need a maintenance window for index creation.
- CI includes regression coverage; the isolated restoration script now expects the new revision.
- Local Docker API access denied, so the live migration, concurrent PostgreSQL cleanup and restore drill remain unverified. No existing credentials or production data were deleted. Existing tutor and XP policies remain unchanged; XP/idempotency and audit retention require separate business-policy decisions.

Follow-up: isolated PostgreSQL schema test passed with real row-level locking, SKIP LOCKED, bounded deletion, active-credential preservation and repeated cleanup. Only synthetic rows were removed.
