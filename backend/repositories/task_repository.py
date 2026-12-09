from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.models import Task, TaskOutbox


class TaskRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        type: str,
        user_id: int | None = None,
        input_ref: str | None = None,
        *,
        dispatch_args: list | None = None,
        request_key: str | None = None,
    ) -> Task:
        task = Task(
            type=type,
            user_id=user_id,
            input_ref=input_ref,
            status="pending",
            request_key=request_key,
        )
        self.db.add(task)
        if dispatch_args is not None:
            self.db.flush()
            self.db.add(TaskOutbox(task_id=task.id, args=dispatch_args))
        self.db.commit()
        self.db.refresh(task)
        return task

    def get(self, task_id: str) -> Task | None:
        return self.db.query(Task).filter(Task.id == task_id).first()

    def _transition(self, task_id: str, sources: tuple[str, ...], *, commit=True, **values) -> bool:
        result = self.db.execute(
            update(Task)
            .where(Task.id == task_id, Task.status.in_(sources))
            .values(**values)
            .execution_options(synchronize_session="fetch")
        )
        changed = result.rowcount == 1
        if commit:
            self.db.commit()
        return changed

    def set_running(self, task_id: str) -> bool:
        return self._transition(task_id, ("pending", "retrying"), status="running", error=None)

    def set_complete(self, task_id: str, result_dict: dict[str, Any], *, commit=True) -> bool:
        return self._transition(
            task_id, ("running",), status="completed", result=result_dict, error=None, commit=commit
        )

    def set_failed(self, task_id: str, error_str: str) -> bool:
        return self._transition(
            task_id, ("pending", "running", "retrying"), status="failed", error=error_str
        )

    def set_publish_failed(self, task_id: str, error_str: str) -> bool:
        return self._transition(task_id, ("pending",), status="failed", error=error_str)

    def set_retrying(self, task_id: str, error_str: str) -> bool:
        return self._transition(task_id, ("running",), status="retrying", error=error_str)

    def set_stage(self, task_id: str, stage: str) -> None:
        task = self.get(task_id)
        if task and task.status == "running":
            current = dict(task.result or {})
            current["stage"] = stage
            self._transition(task_id, ("running",), result=current)
