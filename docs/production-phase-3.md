# Phase 3: backend module boundaries

## Implemented
- Typed, immutable database, Redis and paper quota configuration; connection URLs are excluded from dataclass representations.
- Shared HTTP limiter independent of the application entrypoint; removed four router-to-server dependencies.
- Extracted duplicated quota policy, bounded upload reader, read-model serialization, graph presentation and paper authorization.
- Moved task SSE into the task router and shared authorization between polling and streaming.
- Defined a typed polling response and injectable outbox publisher protocol.
- Extracted startup validation and catalogue seeding; SQL sessions close reliably.

## Compatibility
All 21 HTTP method/path pairs from the paper and task routers remain present. Existing quota constants and legacy helper imports remain available. Configured REDIS_URL is now the fallback for cache/session/rate-limit clients unless explicitly overridden, allowing managed Redis to be used consistently. Review logical database isolation settings before deploying.

## Validation
Three isolated pytest tests passed (configuration, presentation and task access/response). AST route comparison, Python compilation, Ruff and git diff checks passed. No production services contacted. Full application integration and runtime API contract validation remain outstanding.

## Remaining
Continue extracting complex tutor, learning, architecture and Dojo application services as behavior is covered by integration tests. Introduce a full application factory/lifespan and provider adapters for LLM, storage and sandbox in the next phase; existing bootstrap still executes at application import to preserve compatibility. No migration added in Phase 3.
