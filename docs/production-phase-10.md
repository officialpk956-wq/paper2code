# Phase 10 - Backup and disaster recovery

Scope assumption: continuation of the production backend roadmap, focused on outstanding backup/restore acceptance (not historical UI Phase 10).

- Database dumps use temporary files rather than buffering the entire database in memory. Archive validation uses pg_restore --list and records SHA-256 and byte count.
- Backup bucket R2_BACKUP_BUCKET_NAME is required and must differ from the papers bucket. Configure it as private, with bucket-scoped credentials, no public access, and retention/lifecycle policy (recommended 30 days). The code checks the bucket name, not its actual access policy.
- PostgreSQL credentials are decoded into subprocess environment, not command arguments. TLS defaults to verify-full; configure sslrootcert if required. Failure alerts omit raw subprocess output/credentials.
- Docker includes PostgreSQL client tools; confirm client major version is at least the database server major version.
- CI dumps the migrated ephemeral database, restores into p2c_ci_restore, and checks schema readiness. This is an empty/synthetic database drill, not proof of production recovery. No production backups were taken or restored.
- Before release: provision private bucket and least-privilege credentials, configure retention, monitor backup freshness and alert failures, verify downloaded SHA-256 against stored metadata and perform a staging restore with representative data and measured recovery time. Coordinate separate R2 paper artifacts and external vector data recovery. Target RPO <=24h / RTO <=4h, unmeasured.

Phase 9 remaining distributed lease and live integration items are not closed by this phase.

## Completion follow-up

- Admin-only `GET /api/health/backup` returns 200 for a recent archive with consistent metadata and 503 for stale, missing, malformed, or unreachable backup storage. The default freshness threshold is 30 hours; configure an authenticated external monitor. This is not a full remote byte-integrity check.
- `download_verified_backup` downloads to a private temporary directory, compares SHA-256 and byte count, checks the PostgreSQL archive listing, and refuses to overwrite existing files. Restore only into an isolated database after validation.
- `R2_BACKUP_BUCKET_NAME` is documented in `.env.example`. Set a private bucket policy and lifecycle retention in R2; no automatic deletion is performed by this application.
- Local Docker engine access is denied by Windows and PostgreSQL CLI tools are not installed on the host. No live restore or private bucket provisioning was attempted. CI restore drill remains the live acceptance gate; actual recovery time and retention policy require verification.

## Live PostgreSQL follow-up (local disposable container)

The full Alembic upgrade on PostgreSQL 16 at loopback port 5433 succeeded through r9s0t1u2v3w4 after dependency ordering repairs, fixed historical table definitions (including learner_progress), removal of duplicate schema operations, and conditional handling of the obsolete user_sessions table. Schema readiness passed (revision, tables and columns). The 100-attempt PostgreSQL claim test and six backup tests passed (7 total). Existing deployments at intermediate revisions and historical downgrades have not been validated; review against a sanitized snapshot before deployment. The historical missing tables are created only if absent, and are not automatically dropped by downgrade to avoid destroying potentially preexisting data.

Docker engine named-pipe access remains denied in the agent environment; the container port is reachable but container-side pg_dump/pg_restore must be executed in Docker-enabled PowerShell. Run scripts/test-postgres-restore.ps1; it checks source identity and revision, creates a unique restore database, validates archive listing and SHA-256, restores with exit-on-error, compares revisions/table and representative row counts, and reports elapsed time. It retains the isolated archive and restore DB. This script has not yet executed successfully; no production data was accessed.

## Restore acceptance evidence

User ran scripts/test-postgres-restore.ps1 successfully in Docker-enabled PowerShell. Result: RESTORE PASS, target p2c_ci_restore_17bef7e36493, revision r9s0t1u2v3w4, 30 tables, elapsed 9.1311722 seconds. SHA-256 reported: a11126be0a32610b020c7c2f738bd6504559d4abdf21c8e7d271278e9ec53477. Representative row-count comparison passed. Independently connected to the restored database via localhost:5433 and confirmed application schema readiness and 30 tables. Local PostgreSQL restore gate is PASS; cloud bucket policy, retention, actual remote download and representative production-scale RPO/RTO remain unverified. No production data touched.

Latest local Docker restoration (user-run, independently verified through PostgreSQL): RESTORE PASS; isolated database p2c_ci_restore_8c47ef1fd485; revision v3w4x5y6z7a8; 34 tables; elapsed 8.1096554 seconds; reported SHA-256 a120bb73a51eaadae49ce1737632e0d41d1862fc865e65f048f1cd9a5709500d. Independent read-only connection confirmed revision and table count. Archive and restored database retained. This supersedes the earlier local restore blocker; production-scale restoration and Docker full-stack startup/redelivery remain unverified.
