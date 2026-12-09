"""Read-only release configuration and connection capacity checks."""

import json
import os
from urllib.parse import urlsplit

from sqlalchemy.engine import make_url

from backend.config import DatabaseSettings, RedisSettings


def check(env):
    errors = []
    capacity = None
    if env.get("ENVIRONMENT", "").lower() != "production":
        errors.append("ENVIRONMENT must be production")
    try:
        db = DatabaseSettings.from_env(env)
        url = make_url(db.url)
        if url.get_backend_name() != "postgresql" or not url.host or not url.database:
            errors.append("DATABASE_URL must identify PostgreSQL")
        if url.query.get("sslmode") not in ("verify-full", "verify-ca", "require"):
            errors.append("DATABASE_URL must explicitly enable TLS")
        processes = int(env.get("RELEASE_DB_PROCESSES", "0"))
        maximum = int(env.get("RELEASE_DB_MAX_CONNECTIONS", "0"))
        reserve = int(env.get("RELEASE_DB_RESERVED_CONNECTIONS", "0"))
        if processes <= 0 or maximum <= 0 or reserve <= 0 or reserve >= maximum:
            errors.append("Explicit positive process, database limit and reserve counts required")
        else:
            capacity = processes * (db.pool_size + db.max_overflow)
            if capacity > maximum - reserve:
                errors.append("Configured connection ceiling exceeds available database capacity")
        if db.echo:
            errors.append("SQL statement echo must be disabled")
    except Exception:
        errors.append("Invalid database or capacity configuration")
    try:
        settings = RedisSettings.from_env(env)
        if any(
            urlsplit(value).scheme != "rediss" or not urlsplit(value).hostname
            for value in (
                settings.broker,
                settings.result_backend,
                settings.cache,
                settings.sessions,
                settings.rate_limit,
            )
        ):
            errors.append("Production Redis URLs must use TLS")
    except ValueError:
        errors.append("Invalid Redis configuration")
    if env.get("DOJO_DISTRIBUTED_ADMISSION", "true").lower() != "true":
        errors.append("Distributed Dojo admission must be enabled")
    try:
        if int(env.get("DOJO_GLOBAL_CONCURRENCY", "8")) < 1:
            raise ValueError
    except ValueError:
        errors.append("DOJO_GLOBAL_CONCURRENCY must be positive")
    if not env.get("R2_BACKUP_BUCKET_NAME") or env.get("R2_BACKUP_BUCKET_NAME") == env.get(
        "R2_BUCKET_NAME"
    ):
        errors.append("Separate private backup bucket required")
    return {"ready": not errors, "errors": errors, "database_connection_ceiling": capacity}


if __name__ == "__main__":
    result = check(os.environ)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ready"] else 1)
