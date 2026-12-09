# Phase 1 production security rollout

The production API now performs a read-only Alembic head and table/column readiness check. It does not create tables or patch missing columns. Development still creates tables for local tests.

## Release procedure

- Take and verify a database backup; use a separate staging database to rehearse.
- Inspect the existing schema and Alembic revision. Historical deployments used create_all and schema healing, so existing databases may be unversioned or drifted. Do not blindly stamp head or rerun initial migrations over existing tables.
- For an already versioned database, review and test the migration chain in staging before running `python -m alembic upgrade head` as a single controlled pre-deploy job.
- For an unversioned or drifted database, reconcile the schema against the migration history first, then establish an accurate revision. Do not stamp until independently verified.
- Configure valid Redis TLS certificates for rediss URLs. The application requires certificate and hostname verification; no insecure certificate fallback.
- Deploy API and worker with the same release; smoke-test authentication, upload and task status.
- Keep the previous release available for rollback. Do not downgrade a populated database without a reviewed migration/backup plan.

Admin health diagnostics now return booleans rather than connection URLs. The E2B execution probe requires administrator authentication. Uploads default to private unless the caller explicitly requests public visibility. Previously published papers are not modified.

Production rollout and live PostgreSQL migration verification remain pending.
