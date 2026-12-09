# Phase 27 - Disaster recovery and fault injection

## Verified deterministic results
20 passed, 2 skipped in 6.37s across Phase 27, Phase 8, Phase 11, Phase 4 transport and Phase 19. Skips were optional real PostgreSQL and Redis integration fixtures without configured DSNs in this run. Four new mandatory CI cases: transaction commit failure rolls back task and outbox atomically; broker outage and lost ACK preserve pending work, duplicate delivery is fenced after expired lease recovery; Redis admission fails closed then recovers; provider timeout does not transparently retry and a later call succeeds with sanitized trace. Faults are injected, not physical service outages.

## Isolated real-service chaos drill
`scripts/test-phase27-chaos.ps1` creates a uniquely named disposable Compose stack, with an internal-only runtime network, no published ports, no production credentials. It stops and restarts PostgreSQL and Redis independently, asserts readiness becomes 503 and returns to 200, records detection/recovery times, verifies a committed marker survived, then runs the existing prefork child-loss redelivery probe. Cleanup removes only the new project and its volumes. `-Keep` retains it for diagnosis. Compose and PowerShell syntax validated; real execution passed in user-operated Docker Desktop on 2026-12-09. No production services stopped.

## Live acceptance evidence (2026-12-09)

| Check | Result |
| --- | --- |
| PostgreSQL outage detection after stop | 1.46 s |
| PostgreSQL restart recovery | 3.78 s |
| Redis outage detection after stop | 1.50 s |
| Redis restart recovery | 2.75 s |
| Committed synthetic marker | Survived |
| Prefork child-loss redelivery | Same task completed |
| Overall chaos acceptance | PASS |

Initial connection-refused traces occurred during startup polling, before the readiness endpoint became available. The probe now reports UNREACHABLE separately from HTTP 503. The isolated containers were removed after the successful drill.

## Provisional recovery objectives
- Dependency outage detection: <=120 seconds in isolated drill; readiness must fail closed, no traffic to unhealthy instance.
- Dependency restart recovery: <=120 seconds after restart begins, measured by readiness. Not a disaster reconstruction target.
- Acknowledged database transactions: zero lost synthetic committed markers across service restart; this is not proof of production RPO. Backup restoration RPO depends on backup age and WAL/PITR settings.
- Worker interruption: expired lease recovery bounded by 15-minute lease plus reconciler interval; no stale-owner completion. Broker child redelivery probe has 120-second deadline. No claim of exactly-once execution; fencing prevents stale writes.
- Full disaster RTO/RPO remain unverified in deployed staging. Previous logical restore drill measured ~8.11 seconds for isolated database, not full service restoration. Provider outage tests use synthetic failure, not actual provider disruption.

## Recovery actions
Confirm impacted dependency and release; check readiness and outbox health; restore dependency without purging queues; use existing bounded reconciliation; confirm fenced task ownership and durable records; check provider quotas before retrying. Escalate to restore drill if database state is lost; never restore over production directly. Document elapsed detection, recovery, committed records and unresolved impact.
