"""Stable identity for confirmed uploads; never stores the raw object key."""

import hashlib

from backend.models import Task


def confirmation_key(user_id: int, object_key: str) -> str:
    return hashlib.sha256(f"paper-confirm:{user_id}:{object_key}".encode()).hexdigest()


def find_confirmation(db, user_id: int, request_key: str):
    return db.query(Task).filter_by(user_id=user_id, request_key=request_key).first()


def confirmation_response(task):
    return {
        "task_id": task.id,
        "status": task.status,
        "poll_url": f"/api/tasks/{task.id}",
        "paper_id": (task.result or {}).get("paper_id"),
        "message": "Upload already confirmed. Poll for the processing result.",
    }
