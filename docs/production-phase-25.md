# Phase 25 - Backend performance and capacity acceptance

## Verified local results (2026-12-09)
Four-connection PostgreSQL pool, no overflow, isolated disposable schema; real JWT/authentication and HTTP routers through in-process ASGI TestClient. 64 requests per concurrency level, alternating two users, authenticated profile, allowed private paper and intentionally denied private paper. No external provider calls needed for this benchmark. 256 total requests; zero unexpected responses, peak four checked-out connections, zero checked-out at the end of each run.

| Concurrent callers | Requests/sec | p50 ms | p95 ms | Max ms | Process CPU seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 37.56 | 23.54 | 40.68 | 55.09 | 0.984 |
| 4 | 85.44 | 43.43 | 66.82 | 102.68 | 0.891 |
| 8 | 90.19 | 80.02 | 109.29 | 129.16 | 0.750 |
| 16 | 84.58 | 169.89 | 226.08 | 308.05 | 0.875 |

100-job PostgreSQL outbox test: simulated broker outage preserves all 100 unpublished jobs; bounded batches of 20 subsequently publish all jobs with no duplicate dispatch in this single-dispatcher run. All 100 jobs claim and complete through fencing, zero pending and no checked-out connections at end. Dispatch 2.568 seconds (38.94/sec); synthetic publisher, not Celery throughput. Both Phase 25 tests individually emitted PASS. These are mandatory CI cases.

## Interpretation
Eight callers was the throughput peak in this run; sixteen increased p95 by about 107% while throughput fell 6.2%. This is a local read-path observation, not a production concurrency setting. Do not enlarge the DB pool or weaken auth based on this test. Existing database connection budget and distributed sandbox admission remain in effect. Actual throughput depends on request mix, deployment processes, network, storage, provider latency and quotas.

## Remaining checks
- Prior Phase 14 PostgreSQL hot-row grading and Phase 19 Redis admission measurements are documented separately. Fresh combined rerun encountered an execution safety rejection for unexpected outbound Application Insights telemetry; only the already emitted HTTP PASS is counted, not the remaining combined suite results. No authorization to disclose that telemetry. Outbox test ran separately and passed.
- Docker worker redelivery was previously verified by operator; actual sustained Celery broker throughput, process memory/RSS, deployed HTTP load/soak and multi-replica testing remain pending. No live provider throughput/cost benchmark was run; individual Phase 22 live calls are not load evidence. Real staging target still absent. No production traffic, changes or deployment.

## Follow-up capacity verification (2026-12-09)
- Fresh combined Phase 14 + Phase 19 run: **9 passed in 11.44 seconds**, with real loopback Redis and PostgreSQL, non-loopback socket access disabled. 64 grading submissions at concurrency 16, four DB connections, 10.4/s, p50 1382.1 ms, p95 2402.4 ms, max 2894.5 ms; all persistence and pool-release assertions passed. Standalone Redis suite: 7 passed in 3.09 seconds.
- Local Redis admission process memory: 2,000 acquire/release operations in ten batches of 200, eight threads; baseline RSS 31.71 MiB, final 32.37 MiB, peak 32.51 MiB; all ten batches left zero leases. Samples after first batch ranged 32.34–32.37 MiB. This is scoped process profiling, not API/Celery full-stack memory or long-term leak proof.
- `scripts/phase25_celery_soak.py`: bounded 2,400-task real broker probe with separate Windows threaded worker, unique queue and Redis prefix, six batches and working-set measurements. Execution stopped by safety review due to unexpected outbound Application Insights telemetry; no pass or throughput claim. Child environment now explicitly excludes inherited credentials. Full Celery application/prefork throughput still unverified.
- `scripts/phase25_live_capacity.py --live --check ai`: prepared 12 synthetic Groq requests, concurrency 2, bounded tokens, zero retries, aggregate latency/token/cost accounting; not executed here because external provider access is restricted. Missing provider cost is not counted as zero. This measures the transport path, not entire PDF/E2B generation.
- `scripts/phase25_live_capacity.py --live --check staging`: checked prerequisites and correctly blocked because P2C_STAGING_URL, P2C_STAGING_TOKEN and P2C_RELEASE_SHA are absent. Benchmark checks staging release before/after 100 authenticated read requests at concurrency 4. No production traffic sent.
- `scripts/phase25_memory_probe.py`: repeatable Windows RSS probe. All three scripts are local repository additions; no deployment or commit performed.

## API process RSS follow-up
Fresh isolated PostgreSQL ASGI test (256 authenticated/authorization requests, 64 each concurrency 1/4/8/16) passed, zero unexpected statuses, peak four DB connections. Windows RSS before test imports 39.05 MiB, after test 132.17 MiB, peak 148.03 MiB. Includes pytest and application imports; not a steady-state leak test or deployed worker measurement. Measured throughput 61.32/100.05/133.92/129.52 requests per second respectively. Docker engine remains permission denied; no fresh Celery soak results. Render workspace discovery succeeded, but staging workspace selection and disposable credentials are not confirmed; no staging traffic issued. External Groq calls remain outside the session network allowlist.

## Operator-provided live capacity evidence
- Celery transport soak: PASS, 2,400/2,400 results verified, six batches of 400, four worker threads, 1220.67 seconds (~1.97 tasks/sec). Batch times 201.81, 202.91, 202.86, 203.00, 202.83, 202.25 seconds. This verifies sustained synthetic broker delivery, not production task throughput. Sequential result waits appear consistent with ~0.5s polling overhead per task; bottleneck not proven. RSS reported 4.21 MiB initially and 3.83 MiB finally, but the Windows venv launcher PID may not be the actual Python worker PID. Do not accept these values as worker RSS. Probe now captures RSS and PID inside the task itself and retrieves results in batches via join_native; corrected measurements require a fresh operator run.
- Groq transport capacity: PASS, 12/12 successes, concurrency 2, 15.453 seconds, 0.78 requests/sec, p50 516 ms, p95 12750 ms, no reported errors, 1020 prompt tokens, 570 completion tokens, provider-reported cost USD 0.0007413 (~USD 0.061775 per 1000 equivalent calls). Tail latency is high relative to median; small sample and synthetic requests only. Not a prediction of full paper generation cost.
- Remaining: corrected actual worker memory and batched throughput rerun, production workload/prefork and deployed staging load. No production changes.

## Corrected Celery collector follow-up
Operator rerun timed out in GroupResult.join_native at 60 seconds; actual-worker RSS still unverified. Replaced pub/sub native join with bounded Redis MGET polling of durable task-result keys (300-second batch deadline, progress diagnostics, explicit terminal failure handling and original-order validation). Compilation and three isolated collector checks passed (out-of-order results, timeout, terminal failure). Full broker rerun is still needed; original 2400-task delivery pass remains valid.

## Final operator rerun: corrected Celery result collection and worker RSS
PASS: 2400/2400 tasks, six batches of 400, elapsed 1221.08 seconds, 1.97 tasks/sec, actual worker PID 14432. Baseline RSS 52.74 MiB, peak 53.41 MiB, final sample 21.50 MiB. Batch (seconds, RSS MiB): (202.84,43.84), (203.56,21.82), (203.86,21.63), (203.62,21.43), (203.62,21.20), (203.56,21.50). No sustained RSS growth observed in this synthetic threaded-worker workload; RSS is not private committed memory and does not prove absence of leaks. Durable MGET collection passed but did not improve throughput relative to the earlier 1.97/s run, so the earlier result-wait bottleneck hypothesis is not supported by this comparison. Investigate broker publish, worker scheduling and collection timing separately before tuning. Local synthetic Celery throughput and worker RSS gates verified; production workload/prefork capacity and deployed staging load remain unverified. Groq transport capacity and cost previously passed. No production changes.
