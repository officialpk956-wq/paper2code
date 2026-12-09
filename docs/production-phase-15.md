# Phase 15 - Backend security hardening

## Findings and fixes
- Public Dojo related-paper recommendations now filter to public papers.
- AI code review receives only explicit sample cases (maximum three); hidden cases, legacy harness and stored sandbox output are excluded. Existing review text is not modified. Reviews return cached results and are rate limited (10/hour per account in the API process).
- JWT key rings reject short secrets, non-string secrets and invalid key IDs; access authentication requires a typed access claim, integer user ID/version, matching email and current token version. Old tokens lacking the access claim require sign-in again.
- Expired rotated refresh tokens cannot use the rotation grace period; detected replay revokes access token versions as well as refresh sessions.
- Retired problems cannot be newly graded or persisted after retirement.
- Added migration t1u2v3w4x5y6 for previously unmanaged user_sessions, verification_tokens, reset_tokens, audit_logs. It preserves existing tables, refuses destructive downgrade, and readiness imports auth metadata explicitly. If existing tables differ, reconcile schema before production rollout.

## Verification
- Disposable PostgreSQL upgraded successfully; schema readiness passed with 34 tables.
- Local pip check and Ruff checks passed. CI regression job updated.
- Five older HTTP integration tests require full application fixtures and were not executable under the isolated test invocation. No live external AI, frontend, dependency CVE scan, or penetration test was performed. Review previously stored AI reviews before publication; distributed rate limiting and a full security audit remain follow-up items.
- No production deployment or data modification. Backup restoration script updated to the new revision; restoration drill after this migration remains pending.
