"""Database-backed paper worker ownership and bounded redelivery."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import update

from backend.models import Task, TaskOutbox

LEASE = timedelta(minutes=15)


class LeaseLost(RuntimeError):
    pass


def utcnow():
    return datetime.now(UTC).replace(tzinfo=None)


def claim(db, task_id, *, now=None):
    now = now or utcnow()
    token = str(uuid4())
    changed = db.execute(
        update(Task)
        .where(Task.id == task_id, Task.status.in_(("pending", "retrying")))
        .values(status="running", lease_token=token, lease_until=now + LEASE, error=None)
    ).rowcount
    db.commit()
    return token if changed == 1 else None


def fenced_update(db, task_id, token, *, now=None, commit=True, **values):
    now = now or utcnow()
    changed = db.execute(
        update(Task)
        .where(
            Task.id == task_id,
            Task.status == "running",
            Task.lease_token == token,
            Task.lease_until > now,
        )
        .values(**values)
    ).rowcount
    if commit:
        db.commit()
    return changed == 1


def heartbeat(db, task_id, token, stage=None, *, now=None):
    now = now or utcnow()
    values = {"lease_until": now + LEASE}
    if stage is not None:
        values["result"] = {"stage": stage}
    if not fenced_update(db, task_id, token, now=now, **values):
        raise LeaseLost("Paper execution lease lost")


def recover_expired(db, *, now=None, limit=50, max_recoveries=2):
    now = now or utcnow()
    rows = (
        db.query(Task.id, Task.lease_token, Task.recovery_count, TaskOutbox.args, Task.type)
        .outerjoin(TaskOutbox, TaskOutbox.task_id == Task.id)
        .filter(
            Task.status.in_(("running", "retrying")),
            Task.lease_token.is_not(None),
            Task.lease_until <= now,
        )
        .limit(limit)
        .all()
    )
    recovered = failed = 0
    for task_id, token, count, args, kind in rows:
        # Only durable R2 inputs are safe to replay on a different worker.
        replay = bool(
            args
            and isinstance(args[0], str)
            and (kind == "dojo.execute" or args[0].startswith("r2://"))
            and count < max_recoveries
        )
        changed = db.execute(
            update(Task)
            .where(
                Task.id == task_id,
                Task.status.in_(("running", "retrying")),
                Task.lease_token == token,
                Task.lease_until <= now,
            )
            .values(
                status="pending" if replay else "failed",
                lease_token=None,
                lease_until=None,
                recovery_count=count + 1 if replay else count,
                error=None if replay else "Worker lease expired",
                result=None,
            )
        ).rowcount
        if changed != 1:
            continue
        if replay:
            db.execute(
                update(TaskOutbox)
                .where(TaskOutbox.task_id == task_id)
                .values(published_at=None, last_attempt_at=None)
            )
            recovered += 1
        else:
            if kind == "dojo.execute" and args:
                db.execute(
                    update(TaskOutbox)
                    .where(TaskOutbox.task_id == task_id)
                    .values(args=[None, *args[1:]])
                )
            failed += 1
    db.commit()
    return {"recovered": recovered, "failed": failed}
