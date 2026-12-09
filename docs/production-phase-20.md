# Phase 20 — Backend acceptance testing

## Verified locally
- 64 passed, 2 skipped, 0 failures in 12.13 seconds across 10 selected regression files (phases 5, 7, 8, 10, 11, 16–20).
- New in-process HTTP tests mount actual task and health routers onto FastAPI, use a disposable SQLite database and mocked authentication/dependencies. Verify anonymous rejection, owner/admin access, cross-user denial, terminal SSE, broker outage and recovery, duplicate claim fencing, expired worker recovery and stale completion rejection, health readiness down/up and liveness independence.
- CI migration-readiness job includes Phase 20 tests and captures JUnit results as an artifact. Existing PostgreSQL migration/readiness, restore drill and Redis integration checks remain in the same job.

## Not verified
- Live PostgreSQL lease concurrency and live Redis admission were skipped (disposable services not configured). Docker access has been denied in earlier phases. No full production application boot, real provider calls, authenticated token issuance flow, frontend, public endpoint load, or staging deployment was tested. Existing tests requiring broader app/provider imports were excluded from this local run; no claim of full suite success.
- The health endpoint tests simulate dependency failure; they do not demonstrate actual failover or worker availability. The HTTP harness overrides identity for authorization tests; it does not test JWT issuance or signature validation.
- Release readiness is conditional on successful CI and staging verification; no production migration, deployment or commit was made.

## Reproduce the selected offline regression run
`pytest --noconftest tests/test_phase20_acceptance.py tests/test_phase5_release.py tests/test_phase7_acceptance.py tests/test_phase8_recovery.py tests/test_phase10_backup.py tests/test_phase11_leases.py tests/test_phase16_ai_quality.py tests/test_phase17_retention.py tests/test_phase18_performance.py tests/test_phase19_scaling.py -q`

## Follow-up verification (Phase 20/21)
- Direct test PostgreSQL connection on loopback 5433 verified database `p2c_ci`, then successfully applied both pending index migrations and passed schema readiness.
- Live Redis on loopback 6387, isolated database 15 and unique test key, passed concurrent Lua admission. Live PostgreSQL claims, fencing and Dojo stress also passed. 28 tests, zero skipped; synthetic grader only. Selected offline suite after release gate changes: 69 passed, 2 skipped. These suites overlap; do not sum counts as unique tests.
- CI now fails if mandatory live acceptance cases are skipped or missing. Actual production provider/staging and restore tests remain outstanding.
