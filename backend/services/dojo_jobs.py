"""Durable, account-scoped submission identity and fenced execution."""

import hashlib
import json

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from backend.models import Problem, Task, TaskOutbox
from backend.repositories.task_repository import TaskRepository
from backend.services.dojo_recording import grade_and_record
from backend.services.worker_leases import claim, fenced_update


class SubmissionConflict(ValueError):
    pass


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def enqueue(db, user_id, problem, code, stdin="", key=None):
    identity = digest(["dojo", user_id, key]) if key else None
    fingerprint = digest([problem.id, code, stdin])
    if identity:
        existing = db.query(Task).filter_by(request_key=identity).first()
        if existing:
            return replay(db, existing, fingerprint), False
    try:
        task = TaskRepository(db).create(
            "dojo.execute",
            user_id,
            problem.id,
            request_key=identity,
            dispatch_args=[code, fingerprint, problem.version],
        )
        return task, True
    except IntegrityError:
        db.rollback()
        if not identity:
            raise
        existing = db.query(Task).filter_by(request_key=identity).first()
        if existing is None:
            raise
        return replay(db, existing, fingerprint), False


def replay(db, task, fingerprint):
    outbox = db.get(TaskOutbox, task.id)
    if not outbox or outbox.args[1] != fingerprint:
        raise SubmissionConflict("Idempotency key already used for a different submission")
    return task


def response(task):
    if task.status == "completed":
        return {**task.result, "status": "completed"}
    return {
        "task_id": task.id,
        "status": task.status,
        "poll_url": f"/api/tasks/{task.id}",
        "error": task.error,
    }


def scrub(db, task_id):
    outbox = db.get(TaskOutbox, task_id)
    if outbox:
        db.execute(
            update(TaskOutbox)
            .where(TaskOutbox.task_id == task_id)
            .values(args=[None, *outbox.args[1:]])
        )


def execute(db, task_id, code, *, grader=None):
    token = claim(db, task_id)
    if not token:
        return
    try:
        task = db.get(Task, task_id)
        problem = db.get(Problem, task.input_ref)
        outbox = db.get(TaskOutbox, task_id)
        if (
            not problem
            or problem.is_retired
            or not task.user_id
            or (outbox and problem.version != outbox.args[2])
        ):
            raise ValueError("Submission problem unavailable or changed")
        # Durable payload is authoritative; legacy jobs have no outbox.
        if outbox:
            code = outbox.args[0]
        result = grade_and_record(db, task.user_id, problem, code, commit=False, grader=grader)
        if not fenced_update(
            db,
            task_id,
            token,
            commit=False,
            status="completed",
            result=result,
            error=None,
            lease_token=None,
            lease_until=None,
        ):
            db.rollback()
            return
        scrub(db, task_id)
        db.commit()
    except Exception:
        db.rollback()
        if fenced_update(
            db,
            task_id,
            token,
            commit=False,
            status="failed",
            error="Submission processing failed",
            lease_token=None,
            lease_until=None,
        ):
            scrub(db, task_id)
            db.commit()
        else:
            db.rollback()
        raise
