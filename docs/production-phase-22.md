# Phase 22 - Backend journey acceptance

## Verified locally
- Complete Phase 22 suite: 6 passed in 28.62 seconds, including real PostgreSQL in a uniquely named disposable schema. SQLite and PostgreSQL both exercise real HTTP routers, JWT signing/validation, SQLAlchemy transactions and separate request sessions.
- Registration, verification replay rejection, login, profile access, refresh rotation, logout-all and token revocation.
- Private paper isolation, idempotent Dojo submission, conflicting payload rejection, exactly one submission and XP increment. External sandbox replaced with a deterministic grader.
- Invalid PDF signature rejection, durable outbox after simulated broker failure, retry, duplicate dispatch prevention, task authorization and fenced completion. Object storage and publishing mocked.
- Actual two-page synthetic PDF extraction, graph-to-PyTorch skeleton syntax and explicit linear dimensions. Fixed code generation to honor in_features and out_features.
- Learning progress persists, repeat completion does not duplicate XP, separate user progress stays isolated. Tutor history persists across turns and a foreign session ID cannot retrieve another user's history. Tutor provider mocked; no external network during PDF/tutor tests.
- 14 adjacent PostgreSQL/Redis regression checks passed in prior validation. Docker stack startup and worker redelivery were separately verified by the operator.
- CI includes the Phase 22 suite; all six named cases are mandatory in the release evidence gate. Missing or skipped cases block release.

## Remaining external acceptance gates
- Real-provider paper-to-code fidelity, hosted sandbox execution and live tutor responses remain unverified. These need a controlled staging environment and provider credentials; a syntax-valid skeleton is not proof of paper fidelity.
- Full deployed-process HTTP journeys with actual object storage and broker are distinct from the local HTTP tests and isolated Docker worker recovery probe.
- Earlier broad AI regression execution was blocked because of unexpected external Application Insights telemetry. No result is counted for that attempt. The two new AI-adjacent deterministic tests passed with network disabled inside the project virtual environment.
- Local Phase 22 deterministic acceptance is complete; external production sign-off is pending.

## Live acceptance runner (pending execution)

Run from a trusted network-enabled host, using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts/test_phase22_live.py --live --check groq
.\.venv\Scripts\python.exe scripts/test_phase22_live.py --live --check e2b
.\.venv\Scripts\python.exe scripts/test_phase22_live.py --live --check tutor
```

For staging, configure `P2C_STAGING_URL` and `P2C_STAGING_TOKEN` locally using a disposable staging account. Never use production or share the token. The staging test creates a private synthetic paper and tutor session; these records remain for inspection.

```powershell
.\.venv\Scripts\python.exe scripts/test_phase22_live.py --live --check staging
```

The runner exits nonzero for any failed or blocked check and emits only a compact JSON result. Run all checks with `--check all`. The Groq and E2B key names are present locally, but the managed execution network does not allow either provider endpoint. No explicit staging target was found. Runner compilation, CLI help and synthetic PDF creation passed locally; live checks are not counted as passed. One synthetic architecture test does not establish corpus-wide accuracy or research reproducibility.

## Operator live results (2026-12-09)
- E2B Dojo grading PASS: both correct cases passed, incorrect submission rejected (9.77s).
- Groq-backed tutor PASS: two turns and two provider calls (15.11s). LiteLLM background logging emitted shutdown warnings; tutor behavior passed, logging lifecycle remains a dependency concern.
- Groq PDF-to-code FAIL (117.11s): provider requests and E2B sandbox creation/deletion succeeded, but acceptance assertion failed. Tensor trace showed a vector model incorrectly initialized with image dimensions. Corrected extraction prompt, numeric normalization, initial tensor shape and sandbox input candidate for explicit linear features. Live runner now reports the failing assertion and requires output shape [1, 2]. Live rerun required; do not count this check as passed.
- Staging target and disposable staging token are still missing.

### Operator live Groq retest (2026-12-09)
- PASS in 45.27 seconds, three successful Groq calls using openai/gpt-oss-120b.
- Correct tensor trace: linear (B, 4) -> (B, 2), ReLU (B, 2) -> (B, 2).
- Real E2B sandbox created, generated code validated and sandbox deleted (HTTP 204).
- All three live-provider smoke checks now passed. Remaining external acceptance gate: deployed staging journey, pending an explicit isolated staging target and disposable account token. No corpus-wide fidelity claim is made.
