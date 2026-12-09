"""Operator-run, isolated PostgreSQL restore using an approved production backup."""
import argparse
import hashlib
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def docker(*args):
    result = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=900)
    if result.returncode:
        raise RuntimeError("Docker operation failed: " + args[0])
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--backup-time", required=True, help="Trusted snapshot UTC ISO timestamp")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--approved-isolated-host", action="store_true", required=True)
    args = parser.parse_args()
    snapshot = datetime.fromisoformat(args.backup_time.replace("Z", "+00:00"))
    if snapshot.tzinfo is None:
        parser.error("Timestamp must have timezone")
    age = (datetime.now(timezone.utc) - snapshot).total_seconds() / 3600
    if age < 0 or age > 24:
        parser.error("Backup age outside 0-24 hour RPO target")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != args.sha256.lower():
            parser.error("Backup checksum mismatch")
    name = "p2c-dr-" + uuid.uuid4().hex[:12]
    started = time.monotonic()
    created = False
    try:
        docker("run", "-d", "--name", name, "--network", "none", "-e",
               "POSTGRES_HOST_AUTH_METHOD=trust", "-e", "POSTGRES_DB=restore_check", "postgres:16")
        created = True
        deadline = time.monotonic() + 120
        while True:
            try:
                docker("exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "postgres", "-d", "restore_check")
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        docker("cp", str(args.archive.resolve()), name + ":/tmp/restore.dump")
        docker("exec", name, "pg_restore", "--list", "/tmp/restore.dump")
        docker("exec", name, "pg_restore", "--exit-on-error", "--no-owner", "--no-privileges",
               "-U", "postgres", "-d", "restore_check", "/tmp/restore.dump")
        def sql(query):
            return docker("exec", name, "psql", "-X", "-At", "-v", "ON_ERROR_STOP=1",
                          "-U", "postgres", "-d", "restore_check", "-c", query)
        if sql("SELECT version_num FROM alembic_version") != args.revision:
            raise RuntimeError("Revision mismatch")
        for table in ("users", "papers", "learner_progress", "tasks", "usage_log"):
            int(sql("SELECT count(*) FROM public." + table))
        elapsed = time.monotonic() - started
        print(json.dumps({"status": "passed" if elapsed <= 14400 else "failed",
                          "backup_age_hours": round(age, 2), "restore_seconds": round(elapsed, 2),
                          "revision_verified": True, "critical_tables_readable": True}))
        return int(elapsed > 14400)
    finally:
        if created:
            docker("rm", "-f", "-v", name)


if __name__ == "__main__":
    raise SystemExit(main())
