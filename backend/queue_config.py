"""Queue topology shared by workers and deployment configuration."""

QUEUE_NAMES = ("celery", "papers", "dojo", "maintenance", "growth", "indexing", "backups")
TASK_ROUTES = {
    "backend.tasks.paper_tasks.backfill_chunk_embeddings_task": {"queue": "indexing"},
    "backend.tasks.scheduled_tasks.daily_db_backup": {"queue": "backups"},
    "backend.tasks.paper_tasks.*": {"queue": "papers"},
    "backend.tasks.dojo_tasks.*": {"queue": "dojo"},
    "review_submission": {"queue": "dojo"},
    "backend.tasks.scheduled_tasks.*": {"queue": "maintenance"},
    "backend.tasks.growth_tasks.*": {"queue": "growth"},
}
