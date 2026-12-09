"""Private PostgreSQL backup artifacts, never routed through paper storage."""

import hashlib
import os
import subprocess
from pathlib import Path

from sqlalchemy.engine import make_url


def pg_environment(dsn):
    url = make_url(dsn)
    if url.get_backend_name() != "postgresql" or not url.host or not url.database:
        raise ValueError("PostgreSQL host and database required")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    env.update(
        PGHOST=url.host,
        PGDATABASE=url.database,
        PGPORT=str(url.port or 5432),
        PGCONNECT_TIMEOUT="10",
    )
    if url.username:
        env["PGUSER"] = url.username
    if url.password:
        env["PGPASSWORD"] = url.password
    mode = url.query.get("sslmode", "verify-full")
    if mode not in ("require", "verify-ca", "verify-full") and not (
        url.host == "127.0.0.1" and url.database == "p2c_ci"
    ):
        raise ValueError("TLS required for backup")
    env["PGSSLMODE"] = mode
    if url.query.get("sslrootcert"):
        env["PGSSLROOTCERT"] = url.query["sslrootcert"]
    return env


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump_database(dsn, path):
    env = pg_environment(dsn)
    result = subprocess.run(
        ["pg_dump", "--format=custom", "--no-password", "--file", str(path)],
        env=env,
        capture_output=True,
        timeout=300,
    )
    if result.returncode or not Path(path).is_file() or Path(path).stat().st_size == 0:
        raise RuntimeError("Database dump failed")
    result = subprocess.run(["pg_restore", "--list", str(path)], capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError("Backup archive validation failed")
    return {"size_bytes": Path(path).stat().st_size, "sha256": digest(path)}


def upload_backup(client, bucket, key, path, metadata):
    if not bucket or not key.startswith("database-backups/"):
        raise ValueError("Private backup destination required")
    client.upload_file(
        str(path),
        bucket,
        key,
        ExtraArgs={
            "ContentType": "application/octet-stream",
            "Metadata": {"sha256": metadata["sha256"]},
        },
    )
    head = client.head_object(Bucket=bucket, Key=key)
    if (
        head["ContentLength"] != metadata["size_bytes"]
        or head.get("Metadata", {}).get("sha256") != metadata["sha256"]
    ):
        raise RuntimeError("Uploaded backup metadata mismatch")


def download_verified_backup(client, bucket, key, path):
    """Download into a private temporary file and publish only after verification."""
    from tempfile import TemporaryDirectory

    target = Path(path)
    if not bucket or not key.startswith("database-backups/") or target.exists():
        raise ValueError("Private backup and new destination required")
    head = client.head_object(Bucket=bucket, Key=key)
    expected = head.get("Metadata", {}).get("sha256", "")
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise RuntimeError("Missing backup checksum")
    with TemporaryDirectory(dir=target.parent) as directory:
        candidate = Path(directory) / "backup.dump"
        client.download_file(bucket, key, str(candidate))
        if candidate.stat().st_size != head["ContentLength"] or digest(candidate) != expected:
            raise RuntimeError("Downloaded backup integrity mismatch")
        result = subprocess.run(
            ["pg_restore", "--list", str(candidate)], capture_output=True, timeout=60
        )
        if result.returncode:
            raise RuntimeError("Backup archive validation failed")
        # Hard link refuses to overwrite an existing destination, including a racing writer.
        os.link(candidate, target)
    return {"size_bytes": head["ContentLength"], "sha256": expected}


def backup_freshness(client, bucket, *, now=None, max_age_hours=30):
    """Check recent archives without returning object names or credentials."""
    from datetime import UTC, datetime, timedelta

    now = now or datetime.now(UTC)
    cutoff = now - timedelta(hours=max_age_hours)
    latest = None
    # Keys are UTC timestamped; only inspect dates that could meet the freshness target.
    day = cutoff.date()
    while day <= now.date():
        prefix = f"database-backups/{day:%Y%m%d}_"
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                modified = item["LastModified"]
                if (
                    item.get("Size", 0) > 0
                    and cutoff <= modified <= now
                    and (latest is None or modified > latest["LastModified"])
                ):
                    latest = item
        day += timedelta(days=1)
    if latest is None:
        return {"ok": False, "reason": "no_recent_backup"}
    head = client.head_object(Bucket=bucket, Key=latest["Key"])
    checksum = head.get("Metadata", {}).get("sha256", "")
    ok = (
        head["ContentLength"] == latest["Size"]
        and len(checksum) == 64
        and all(c in "0123456789abcdef" for c in checksum)
    )
    return {
        "ok": ok,
        "age_hours": round((now - latest["LastModified"]).total_seconds() / 3600, 2),
        "reason": "fresh" if ok else "invalid_metadata",
    }
