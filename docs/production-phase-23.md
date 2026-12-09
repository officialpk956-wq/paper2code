# Phase 23 - Learner and tutor authorization hardening

## Changes
- Personalized analytics/adaptive endpoints, tutor quiz and learning path require authentication; the legacy X-Learner-ID header cannot select another identity. This intentionally removes anonymous personalized analytics access. Public catalog routes are unchanged.
- Agentic tutor callbacks bind account identity and paper access at the server, allowing public papers and explicitly owned papers; foreign private papers return the same result as missing papers. Tool section lookup uses an allowlist of text sections, and weak-topic lookup refuses foreign identities.
- Shared recommendation/catalog queries exclude private papers and their modules. Dashboard counts and paper recommendations likewise use the public catalog. Private papers remain directly available to their owner through existing paper routes.
- Tutor analytics question counts increment on repeated turns; unexpected tutor and learning errors no longer return raw exception text to clients, including SSE errors.
- Added cross-account canary regression and made it mandatory in the existing CI JUnit release gate. Extended the existing Phase 22 tutor journey to exercise forged learner headers and analytics ownership.

## Scope and release conditions
- This is a targeted authorization hardening phase, not a full independent penetration test. Existing Phase 22 live provider smoke evidence remains valid for the previous tested revision; re-run after release candidate deployment.
- Staging journey, actual production release approval, broad paper fidelity benchmark, and frontend compatibility testing remain pending. No production data or deployment touched.
