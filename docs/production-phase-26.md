# Phase 26 - Observability and operational reliability

## Changes
- Unified server-generated UUID correlation for X-Request-ID and X-Trace-ID; structured completion records contain route template, bounded method, status and duration. Client-supplied IDs and raw paths are not copied into completion logs. Correlation is request-scoped, not distributed tracing across Celery.
- Bounded HTTP method labels and Slack route templates. Existing Slack delivery remains best-effort; configure only approved destinations.
- Prometheus client pinned in both requirements manifests (previously absent). Production /metrics requires METRICS_SCRAPE_TOKEN via Authorization: Bearer; missing configuration denies scraping. Keep Nginx restriction and TLS. Never put token in URL or logs.
- DB-backed aggregate task/outbox gauges and 24-hour settled AI ledger totals across API/worker processes. Cost is recorded ledger cost, not invoice or guarantee of completeness; accounted tokens may include reservation estimates for unknown outcomes. Snapshot failure emits availability=0 rather than false zero backlog. Pending outbox age is an application backlog indicator, not broker queue depth.
- Alert rules: unavailable scrape/snapshot, HTTP 5xx, p95 latency, stale pending work, API process RSS and CPU. Process metrics depend on platform and single-process scrape; use per-instance targets, not load-balanced endpoint, and configure multiprocess metrics before multi-worker API deployment. Durable gauges are shared and must not be summed across replicas.

## Provisional SLOs (not measured production commitments)
| Indicator | Target | Window |
|---|---|---|
| HTTP availability | 99.5% non-5xx, excluding probes | rolling 30 days |
| Ordinary API p95 | <= 1s (exclude selected tutor/upload routes) | rolling 5 minutes |
| Outbox oldest pending | <= 300s | continuous |

Availability error budget is 0.5% of eligible requests (5 failures per 1000); calculate using total eligible requests and 5xx counts, not downtime minutes. Alert thresholds are provisional and need tuning against staging traffic. No traffic means no availability evidence. AI budget is configured separately per user; set provider billing alerts based on actual limits and approved spend.

## Incident runbook
1. Confirm alert and release SHA; check readiness and scrape availability. Identify affected routes and request UUIDs without copying credentials or payloads.
2. On HTTP failures inspect structured logs and DB/Redis health. If tied to release, use approved rollback and verify readiness plus smoke tests.
3. On queue delay inspect outbox and Celery/Flower backlog; check broker reachability and worker health. Recover through existing outbox reconciliation and fencing; never purge queues or replay blindly.
4. On AI latency/errors inspect provider status, ledger outcomes and quotas. Preserve admission limits and avoid retry storms; do not increase paid budgets without approval.
5. On memory/CPU alert compare per-instance RSS/CPU to actual container limits, inspect worker processes separately, and scale only after confirming bottleneck. Treat missing metrics as unknown.
6. Verify recovery and record timeline/impact/root cause/action owner. Review error budget before further release.

## Deployment gate
Install pinned dependencies on trusted host; configure a dedicated scrape token, per-instance scrape targets, TLS and alert routing. Run promtool check rules monitoring/paper2code-alerts.yml and verify scrape, alert delivery and recovery in isolated staging. No live monitoring infrastructure deployed here. Actual broker queue depth, worker resource metrics, distributed tracing, and production alert delivery remain pending.

## Alert calibration follow-up
Repository Fly configuration allocates API 512 MiB and one shared CPU core; actual deployed settings are not verified. Export configured resource limits and alert on RSS >80%/90% (409.6/460.8 MiB for this allocation) and process CPU >80%/95%. Missing resource limits or exporter series trigger warning rather than silently disabling monitoring. These are process measurements, not total container memory or shared CPU throttling. Other deployment targets must explicitly set actual allocation.
Availability alerts use 14.4x (7.2%) fast burn over 5m and 1h, and 6x (3%) slow burn over 30m and 6h against 99.5% SLO; require three recent 5xx errors, preventing one-off paging. Traffic-free windows do not indicate success; low-volume failures below three require independent readiness probes. Ordinary API p95 >1s for 5m requires 20 requests in preceding 5m. Outbox warning at >5m, critical at >15m; max rather than sum across replicas. Missing scrape job and missing durable snapshot are detected. Rules scoped to paper2code job. CI runs pinned promtool validation; local Docker engine access remains denied and promtool is unavailable, so live rule evaluation and alert delivery are not verified.

## Live monitoring acceptance harness
Added isolated Docker Compose monitoring stack (Prometheus v2.55.1, Alertmanager v0.28.1, synthetic fixture and webhook receiver), with internal-only network and no published ports. PowerShell entrypoint scripts/test-monitoring-acceptance.ps1 validates rule/config syntax, waits for actual warning and critical firing, confirms local webhook deliveries, returns metrics to healthy, and confirms resolved webhook deliveries. CI monitoring-rules job also runs the drill. Python compilation, YAML parsing, Compose configuration and PowerShell syntax passed; direct fixture handler metrics/firing/resolved checks passed; loopback HTTP request returned 400 in this environment and was not counted as a pass. Docker API access remains denied inside this agent session; live firing and actual Alertmanager delivery await operator/CI run. No production receiver or credentials used.


## Operator-provided live monitoring acceptance evidence
PASS: isolated Docker project p2c-monitor-f08a681f4ecc. Promtool validated all 15 rules; amtool validated the Alertmanager configuration. Actual Prometheus evaluation triggered the outbox warning and critical alerts, Alertmanager delivered both firing notifications to the isolated webhook, and returning synthetic metrics to healthy resolved both alerts and delivered recovery notifications. All three containers and the isolated network were removed following success. This verifies the synthetic outbox alert delivery chain, not live production scraping, other individual alert conditions, or external notification channels. No production changes.
