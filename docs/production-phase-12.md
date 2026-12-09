# Phase 12 - Transactional Dojo grading

## Implementation
- One shared recording service for synchronous requests and asynchronous workers.
- Submission, best time, streak, XP ledger, achievement, notification and acceptance rate commit together; worker completion joins the same transaction.
- Account then problem row locks serialize persistence, not external judging. Check the problem version before recording.
- Atomic SQL XP increments avoid lost counter updates. Achievement uniqueness uses a savepoint; reward XP is now included in the weekly total and XP ledger.
- Untimed submissions cannot displace an existing timed best.

## Verification
- 21 regression tests passed with the local disposable PostgreSQL 16 database (including eight concurrent grading requests, rollback after a forced late failure, and task completion rollback).
- CI PostgreSQL job includes the new test module.
- No schema change required. No production data accessed.

## Remaining boundaries
- Tests use a deterministic grading stub, not a live sandbox provider.
- Repeated intentional submissions still receive existing per-attempt XP; HTTP request idempotency and automatic recovery of abandoned Dojo jobs are not implemented here.
- Historical best flags and XP are not backfilled.
