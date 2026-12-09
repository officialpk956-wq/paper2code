"""
backend/tasks/scheduled_tasks.py

Celery Beat periodic tasks:
  - cleanup_zombie_tasks    — hourly: mark stuck "running" tasks as failed
  - daily_db_backup         — daily at 03:00 UTC: pg_dump → R2
"""

import datetime
import logging
import os
from datetime import timedelta

from backend.celery_app import celery_app
from backend.database import SessionLocal
from backend.models import Task

log = logging.getLogger(__name__)

ZOMBIE_THRESHOLD_HOURS = int(os.getenv("ZOMBIE_THRESHOLD_HOURS", "2"))
DATABASE_URL = os.getenv("DATABASE_URL", "")
TUTOR_SESSION_RETENTION_DAYS = int(os.getenv("TUTOR_SESSION_RETENTION_DAYS", "90"))
XP_EVENT_RETENTION_DAYS = int(os.getenv("XP_EVENT_RETENTION_DAYS", "365"))


def _do_cleanup_zombie_tasks(db) -> dict:
    """Business logic for zombie cleanup — accepts any SQLAlchemy session."""
    from sqlalchemy import and_, or_

    from backend.services.worker_leases import recover_expired

    recovery = recover_expired(db)
    cutoff = datetime.datetime.utcnow() - timedelta(hours=ZOMBIE_THRESHOLD_HOURS)
    count = (
        db.query(Task)
        .filter(
            Task.status.in_(("running", "retrying")),
            Task.lease_token.is_(None),
            or_(
                and_(Task.updated_at.isnot(None), Task.updated_at < cutoff),
                and_(Task.updated_at.is_(None), Task.created_at < cutoff),
            ),
        )
        .update(
            {
                "status": "failed",
                "error": f"Zombie: task stuck in 'running' for >{ZOMBIE_THRESHOLD_HOURS}h",
            },
            synchronize_session=False,
        )
    )
    db.commit()
    log.info("cleanup_zombie_tasks: marked %d zombie task(s) as failed", count)
    return {"cleaned": count + recovery["failed"], "recovered": recovery["recovered"]}


@celery_app.task(name="backend.tasks.scheduled_tasks.cleanup_zombie_tasks")
def cleanup_zombie_tasks():
    """Find tasks stuck in 'running' and mark them failed. Runs every hour via Beat."""
    db = SessionLocal()
    try:
        return _do_cleanup_zombie_tasks(db)
    except Exception as exc:
        log.error("cleanup_zombie_tasks error: %s", exc)
        return {"error": str(exc)}
    finally:
        db.close()


def _do_daily_db_backup() -> dict:
    """Business logic for DB backup — separated for testability."""
    from backend.middleware.alerting import alert_backup_status

    if not DATABASE_URL.startswith("postgresql"):
        log.info("daily_db_backup: not PostgreSQL — skipping")
        if os.getenv("ENVIRONMENT", "development").lower() == "production":
            alert_backup_status(
                "Skipped — not PostgreSQL",
                "DATABASE_URL does not start with 'postgresql' in production",
            )
        return {"skipped": True, "reason": "not_postgres"}

    from backend.services.storage_service import R2_AVAILABLE

    if not R2_AVAILABLE:
        log.info("daily_db_backup: R2 not configured — skipping")
        alert_backup_status(
            "Skipped — R2 not configured", "R2_AVAILABLE is False; check R2 credentials"
        )
        return {"skipped": True, "reason": "r2_not_configured"}

    from pathlib import Path
    from tempfile import TemporaryDirectory
    from uuid import uuid4

    from backend.services.database_backup import dump_database, upload_backup
    from backend.services.storage_service import _R2_BUCKET_NAME, _r2_client

    bucket = os.getenv("R2_BACKUP_BUCKET_NAME", "")
    if not bucket or bucket == _R2_BUCKET_NAME:
        alert_backup_status("Failed", "Separate private backup bucket required")
        return {"success": False, "error": "Backup bucket configuration required"}
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    key = f"database-backups/{stamp}_{uuid4().hex}.dump"
    try:
        with TemporaryDirectory(prefix="p2c-backup-") as directory:
            path = Path(directory) / "backup.dump"
            metadata = dump_database(DATABASE_URL, path)
            upload_backup(_r2_client(), bucket, key, path, metadata)
        log.info("Database backup uploaded: %s", key)
        return {"success": True, "ref": key, "stamp": stamp, **metadata}
    except Exception:
        log.error("Database backup failed")
        alert_backup_status("Failed", "Database backup failed; inspect worker configuration")
        return {"success": False, "error": "Database backup failed"}


@celery_app.task(name="backend.tasks.scheduled_tasks.daily_db_backup")
def daily_db_backup():
    """Dump PostgreSQL DB → R2 as a dated .dump. Skipped on SQLite/no R2. Runs at 03:00 UTC."""
    return _do_daily_db_backup()


# ---------------------------------------------------------------------------
# Prune old tutor sessions  (Tue 02:00 UTC)
# ---------------------------------------------------------------------------


def _do_prune_tutor_sessions(db) -> dict:
    from sqlalchemy import and_, or_

    from backend.models import TutorSessionRecord

    cutoff = datetime.datetime.utcnow() - timedelta(days=TUTOR_SESSION_RETENTION_DAYS)
    deleted = (
        db.query(TutorSessionRecord)
        .filter(
            or_(
                TutorSessionRecord.last_active_at < cutoff,
                and_(
                    TutorSessionRecord.last_active_at.is_(None),
                    TutorSessionRecord.created_at < cutoff,
                ),
            )
        )
        .delete(synchronize_session=False)
    )
    db.commit()
    log.info("prune_tutor_sessions: deleted %d old session records", deleted)
    return {"deleted": deleted, "cutoff_days": TUTOR_SESSION_RETENTION_DAYS}


@celery_app.task(name="backend.tasks.scheduled_tasks.prune_old_tutor_sessions")
def prune_old_tutor_sessions():
    """Delete TutorSessionRecord rows older than TUTOR_SESSION_RETENTION_DAYS. Runs Tue 02:00 UTC."""
    db = SessionLocal()
    try:
        return _do_prune_tutor_sessions(db)
    except Exception as exc:
        log.error("prune_tutor_sessions error: %s", exc)
        return {"error": str(exc)}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Prune old XP events  (2nd of month 01:00 UTC)
# ---------------------------------------------------------------------------


def _do_prune_xp_events(db) -> dict:
    from backend.models import XPEvent

    cutoff = datetime.datetime.utcnow() - timedelta(days=XP_EVENT_RETENTION_DAYS)
    deleted = (
        db.query(XPEvent).filter(XPEvent.created_at < cutoff).delete(synchronize_session=False)
    )
    db.commit()
    log.info(
        "prune_xp_events: deleted %d XP events older than %d days", deleted, XP_EVENT_RETENTION_DAYS
    )
    return {"deleted": deleted, "cutoff_days": XP_EVENT_RETENTION_DAYS}


@celery_app.task(name="backend.tasks.scheduled_tasks.prune_old_xp_events")
def prune_old_xp_events():
    """Delete XPEvent rows older than XP_EVENT_RETENTION_DAYS. Runs 2nd of month 01:00 UTC."""
    db = SessionLocal()
    try:
        return _do_prune_xp_events(db)
    except Exception as exc:
        log.error("prune_xp_events error: %s", exc)
        return {"error": str(exc)}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Nightly acceptance-rate reconciliation  (04:00 UTC)
# ---------------------------------------------------------------------------


def _do_recalc_acceptance_rates(db) -> dict:
    from sqlalchemy import func

    from backend.models import DojoSubmission, Problem

    problem_ids = [row[0] for row in db.query(DojoSubmission.problem_id).distinct().all()]
    updated = 0
    for pid in problem_ids:
        total = (
            db.query(func.count(func.distinct(DojoSubmission.user_id)))
            .filter(DojoSubmission.problem_id == pid)
            .scalar()
        ) or 0
        passed = (
            db.query(func.count(func.distinct(DojoSubmission.user_id)))
            .filter(DojoSubmission.problem_id == pid, DojoSubmission.passed == True)
            .scalar()
        ) or 0
        rate = round(passed / total, 4) if total > 0 else 0.0
        problem = db.query(Problem).filter_by(id=pid).first()
        if problem is not None and float(problem.acceptance_rate or 0) != rate:
            problem.acceptance_rate = rate
            updated += 1
    if updated:
        db.commit()
    log.info("recalc_acceptance_rates: reconciled %d / %d problems", updated, len(problem_ids))
    return {"problems_checked": len(problem_ids), "problems_updated": updated}


@celery_app.task(name="backend.tasks.scheduled_tasks.recalc_all_acceptance_rates")
def recalc_all_acceptance_rates():
    """Reconcile Problem.acceptance_rate for all problems with submissions. Runs 04:00 UTC."""
    db = SessionLocal()
    try:
        return _do_recalc_acceptance_rates(db)
    except Exception as exc:
        log.error("recalc_acceptance_rates error: %s", exc)
        return {"error": str(exc)}
    finally:
        db.close()


@celery_app.task(name="backend.tasks.scheduled_tasks.dispatch_paper_outbox")
def dispatch_paper_outbox():
    from backend.services.task_outbox import dispatch_pending

    with SessionLocal() as db:
        return {"dispatched": dispatch_pending(db)}


@celery_app.task(name="backend.tasks.scheduled_tasks.prune_expired_credentials")
def prune_expired_credentials():
    from backend.services.credential_retention import prune_expired_credentials as prune

    with SessionLocal() as db:
        result = prune(
            db, dry_run=os.getenv("CREDENTIAL_RETENTION_ENABLED", "false").lower() != "true"
        )
    log.info("Credential retention: %s", result)
    return result
