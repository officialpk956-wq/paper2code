# Phase 4: AI infrastructure hardening

- All direct LiteLLM provider calls in backend/core now pass through a common transport (structured instructor calls, ordinary completions, tool calls and streaming setup).
- Default per-provider request timeout: 60 seconds (LLM_REQUEST_TIMEOUT_SECONDS).
- Default completion token ceiling: 16384 (LLM_MAX_COMPLETION_TOKENS); provider retries disabled at the transport so callers own retries.
- Scoped paper job call budget: 100 transport calls by default (LLM_MAX_CALLS_PER_JOB); daily token checks before provider calls and usage records for reported tokens in paper generation and paper Q&A.
- Paper verification stores metadata-only LLM provenance: prompt version and SHA-256, model, duration, tokens, reported cost and error class. No raw prompt/response stored in the trace.
- Async completion rejects empty responses and resets stale model provenance; circuit cooldown starts at actual failure time.
- Tutor streaming fallback is opt-in rather than defaulting to another provider.
- Generated code reports a code SHA-256 and distinguishes syntax/forward-pass verification from empirical reproduction.

## Remaining and release verification
Daily usage checks are not atomic distributed reservations, and provider-side fallback calls/streaming token totals are not fully accounted for. The existing circuit breaker remains process-local. Full job checkpoint recovery, provider-specific breaker state, complete tutor/learning accounting, and architecture accuracy evaluation against the full paper corpus remain to be validated or implemented. A timeout setting is passed to the provider; this is not an end-to-end wall-clock deadline for all retries. No paid provider or live database was contacted in this phase. The new isolated tests use fake providers only.
