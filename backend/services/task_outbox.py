"""At-least-once dispatch with fair retry ordering and lost-message recovery."""

from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import case, func, or_, update

from backend.models import Task, TaskOutbox


class PaperPublisher(Protocol):
    def __call__(self, task_id: str, args: list) -> None: ...


def publish_paper(task_id: str, args: list) -> None:
    from backend.tasks.paper_tasks import generate_code_from_pdf_task

    generate_code_from_pdf_task.apply_async(
        args=(task_id, *args), task_id=task_id, ignore_result=True, retry=False
    )


def publish_dojo(task_id: str, args: list) -> None:
    from backend.tasks.dojo_tasks import run_dojo_submission_task

    run_dojo_submission_task.apply_async(
        args=(task_id,), task_id=task_id, ignore_result=True, retry=False
    )


def mark_published(db, task_id: str) -> None:
    db.execute(
        update(TaskOutbox)
        .where(TaskOutbox.task_id == task_id)
        .values(published_at=func.now(), last_attempt_at=func.now())
    )
    db.commit()


def dispatch_pending(
    db,
    limit: int = 50,
    *,
    publisher: PaperPublisher | None = None,
    redelivery_after: timedelta = timedelta(hours=1),
    now: datetime | None = None,
) -> int:
    """Republish only pending jobs; duplicate delivery is tolerated by atomic claims."""
    now = now or datetime.now(UTC).replace(tzinfo=None)
    cutoff = now - redelivery_after
    rows = (
        db.query(TaskOutbox, Task.type)
        .join(Task, Task.id == TaskOutbox.task_id)
        .filter(
            Task.status == "pending",
            or_(TaskOutbox.published_at.is_(None), TaskOutbox.published_at <= cutoff),
        )
        .order_by(
            case((TaskOutbox.last_attempt_at.is_(None), 0), else_=1),
            TaskOutbox.last_attempt_at,
            TaskOutbox.created_at,
            TaskOutbox.task_id,
        )
        .limit(limit)
        .all()
    )
    payloads = [(row.task_id, list(row.args), kind) for row, kind in rows]
    db.rollback()
    sent = 0
    for task_id, args, kind in payloads:
        # Avoid publishing a job that has already started since the scan.
        if not db.query(Task.id).filter(Task.id == task_id, Task.status == "pending").first():
            db.rollback()
            continue
        db.execute(
            update(TaskOutbox).where(TaskOutbox.task_id == task_id).values(last_attempt_at=now)
        )
        db.commit()
        try:
            sender = publisher or (publish_dojo if kind == "dojo.execute" else publish_paper)
            sender(task_id, args)
        except Exception:
            continue
        mark_published(db, task_id)
        sent += 1
    return sent


def outbox_health(db, *, now: datetime | None = None) -> dict:
    """Aggregate pending work without exposing identifiers or payloads."""
    now = now or datetime.now(UTC).replace(tzinfo=None)
    pending = (
        db.query(TaskOutbox)
        .join(Task, Task.id == TaskOutbox.task_id)
        .filter(Task.status == "pending")
    )
    total = pending.count()
    unpublished = pending.filter(TaskOutbox.published_at.is_(None)).count()
    oldest = pending.with_entities(func.min(TaskOutbox.created_at)).scalar()
    return {
        "pending": total,
        "unpublished": unpublished,
        "oldest_pending_seconds": max(0, int((now - oldest).total_seconds())) if oldest else 0,
    }
