from random import randint

from sqlalchemy import select, update

from backend.celery_app import celery_app
from backend.database import SessionLocal
from backend.models import Task, TaskOutbox
from backend.services.dojo_jobs import execute
from backend.services.sandbox_admission import SandboxBusy, admission


@celery_app.task(
    bind=True, max_retries=5, time_limit=120, acks_late=True, reject_on_worker_lost=True
)
def run_dojo_submission_task(self, task_id: str, code: str = "", stdin: str = ""):
    # Skip stale broker deliveries before consuming scarce sandbox capacity.
    with SessionLocal() as db:
        if db.scalar(select(Task.status).where(Task.id == task_id)) not in ("pending", "retrying"):
            return
    try:
        with admission.slot(), SessionLocal() as db:
            execute(db, task_id, code)
    except SandboxBusy as exc:
        if self.request.retries < 5:
            raise self.retry(exc=exc, countdown=randint(5, 15))
        # Retry burst exhausted: put durable pending jobs back into the outbox.
        # The periodic dispatcher will publish again; the atomic claim still fences duplicates.
        with SessionLocal() as db:
            db.execute(
                update(TaskOutbox)
                .where(
                    TaskOutbox.task_id == task_id,
                    TaskOutbox.task_id.in_(select(Task.id).where(Task.status == "pending")),
                )
                .values(published_at=None)
            )
            db.commit()
