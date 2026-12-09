# Phase 24 - Staging deployment and release promotion

## Implemented
- CD packages the CI-verified commit, triggers an explicitly configured staging deployment, and runs the staging smoke against that same SHA. Production job depends on staging success. Manual runs still package only; missing enabled deployment webhooks fail closed.
- `/api/health/release` exposes only validated release channel and 40-character revision, with no-store caching. Missing identity returns 503. Deployment tooling must build from the checked-out exact SHA using `--build-arg P2C_RELEASE_SHA=<sha>` and set `P2C_RELEASE_CHANNEL=staging` (or production). The identity is deployment metadata, not cryptographic artifact attestation.
- Staging runner waits up to ten minutes for matching revision, healthy DB/Redis and Celery. It does not send an auth token or create records until that check passes. Then it verifies auth, live tutor, private synthetic upload, worker completion, code verification, and matching revision after the run. A completed task with needs_review or skeleton code is not acceptance. Synthetic records remain for inspection; use disposable account/storage.
- Staging evidence JSON is retained as a CI artifact. Offline regressions are mandatory in the migration-readiness evidence gate.

## Configure before enabling
1. Provision a distinct staging app, PostgreSQL, Redis, vector store and object storage; separate secrets, credentials and buckets from production. Use production-grade environment security settings; `P2C_RELEASE_CHANNEL` is independent of `ENVIRONMENT`. Run migrations and release preflight on staging only. No staging infrastructure was provisioned in this session.
2. Configure GitHub `staging` environment with `P2C_STAGING_URL` (HTTPS origin), `STAGING_DEPLOY_WEBHOOK_URL` secret (deployment integration must honor exact SHA and staging channel), and `P2C_STAGING_TOKEN` secret (disposable authenticated account, valid throughout smoke test). Rotate token before release as needed. Restrict environment access and protect deployment configuration.
3. Set repository variable `ENABLE_STAGING_DEPLOY=true` to opt into staging on CI-verified main pushes. Keep `ENABLE_PRODUCTION_DEPLOY` disabled until staging evidence, release preflight, restore and reviewers are ready. Production webhook must deploy exact SHA, and a webhook response alone is not proof of rollout success.
4. Local operator command from trusted network-enabled host: `python scripts/test_phase22_live.py --live --check staging` with the above staging URL/token and `P2C_RELEASE_SHA` provided in local environment. Never use production credentials or URL.

## Evidence and limitations
- 8/8 targeted local tests passed (three staging gates and five release-gate tests); YAML structure and git diff validation passed. No external requests in these tests. Docker Engine named pipe access remains denied, no explicit staging endpoint or disposable token available. Cloud deployment, end-to-end staging run, current release CI, production promotion and rollback remain unverified. Phase 22 live providers previously passed separately; the staging gate is still open.
