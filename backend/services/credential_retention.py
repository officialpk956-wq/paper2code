"""Bounded retention of expired credentials; never remove active sessions or user content."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import MetaData, Table, delete, select

# Keep expired credentials for 30 days for incident investigation.
CREDENTIAL_TABLES = (
    "user_sessions",
    "verification_tokens",
    "reset_tokens",
    "email_verification_tokens",
    "password_reset_tokens",
)


def prune_expired_credentials(db, *, dry_run=True, batch_size=500, now=None):
    if type(batch_size) is not int or not 1 <= batch_size <= 5000:
        raise ValueError("batch_size must be between 1 and 5000")
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    cutoff = now.astimezone(UTC) - timedelta(days=30)
    connection = db.connection()
    metadata = MetaData()
    counts = {}
    try:
        for name in CREDENTIAL_TABLES:
            table = Table(name, metadata, autoload_with=connection)
            expiry = table.c.expires_at
            boundary = cutoff if expiry.type.timezone else cutoff.replace(tzinfo=None)
            eligible = expiry < boundary
            query = (
                select(table.c.id).where(eligible).order_by(expiry, table.c.id).limit(batch_size)
            )
            if not dry_run and connection.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            ids = list(db.scalars(query))
            counts[name] = len(ids) if dry_run else 0
            if ids and not dry_run:
                counts[name] = db.execute(
                    delete(table).where(table.c.id.in_(ids), eligible)
                ).rowcount
        if dry_run:
            db.rollback()
        else:
            db.commit()
    except Exception:
        db.rollback()
        raise
    return {"dry_run": dry_run, "counts": counts, "batch_size": batch_size}
