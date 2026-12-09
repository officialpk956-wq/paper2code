from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.dependencies import get_current_user
from backend.repositories.task_repository import TaskRepository
from backend.schemas.tasks import TaskStatusResponse
from backend.services.task_access import can_read_task

router = APIRouter(prefix="/api/tasks", tags=["Tasks"])


@router.get("/{task_id}", response_model=TaskStatusResponse)
def get_task(
    task_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    task = TaskRepository(db).get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not can_read_task(task, current_user.id, getattr(current_user, "is_admin", False)):
        raise HTTPException(status_code=403, detail="Not authorized")
    return {
        "id": task.id,
        "status": task.status,
        "type": task.type,
        "result": task.result,
        "error": task.error,
        "created_at": task.created_at.isoformat() if task.created_at else None,
    }


@router.get("/{task_id}/stream")
def stream_task_status(
    task_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    "Server-Sent Events endpoint for real-time task status."
    import asyncio
    import json

    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import StreamingResponse

    from backend.database import SessionLocal
    from backend.repositories.task_repository import TaskRepository

    task = TaskRepository(db).get(task_id)
    if not task or (
        not can_read_task(task, current_user.id, getattr(current_user, "is_admin", False))
    ):
        raise HTTPException(status_code=404, detail="Task not found")

    # Release the request transaction before streaming; each snapshot is short-lived.
    user_id = current_user.id
    is_admin = getattr(current_user, "is_admin", False)
    db.close()

    def snapshot():
        with SessionLocal() as session:
            row = TaskRepository(session).get(task_id)
            if not row or not can_read_task(row, user_id, is_admin):
                return None
            return {"id": row.id, "status": row.status, "result": row.result, "error": row.error}

    async def event_generator():
        last_payload = None
        # Bound each connection; clients may reconnect to resume polling.
        for _ in range(300):
            payload = await run_in_threadpool(snapshot)
            if payload is None:
                break
            if payload != last_payload:
                yield f"data: {json.dumps(payload)}\n\n"
                last_payload = payload
            if payload["status"] in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
