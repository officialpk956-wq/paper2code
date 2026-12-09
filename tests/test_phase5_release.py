from pathlib import Path

from celery import Celery
from kombu import Queue

from backend.queue_config import QUEUE_NAMES, TASK_ROUTES


def test_routes_use_declared_queues_and_special_cases():
    app = Celery("routing-test", broker="memory://", backend="cache+memory://")
    app.conf.task_queues = tuple(Queue(name) for name in QUEUE_NAMES)
    app.conf.task_routes = TASK_ROUTES
    cases = {
        "backend.tasks.paper_tasks.generate_code_from_pdf_task": "papers",
        "backend.tasks.paper_tasks.backfill_chunk_embeddings_task": "indexing",
        "backend.tasks.dojo_tasks.grade": "dojo",
        "review_submission": "dojo",
        "backend.tasks.scheduled_tasks.dispatch_paper_outbox": "maintenance",
        "backend.tasks.scheduled_tasks.daily_db_backup": "backups",
        "backend.tasks.growth_tasks.weekly_digest": "growth",
        "legacy.task": "celery",
    }
    for task, expected in cases.items():
        assert app.amqp.router.route({}, task)["queue"].name == expected


def test_docker_image_keeps_dojo_seed():
    root = Path(__file__).resolve().parents[1]
    assert (root / "backend/scripts/json_dump/dojo_problems_seed.json").is_file()
    assert "!backend/scripts/json_dump/*.json" in (root / ".dockerignore").read_text()


def test_release_packages_ci_revision_and_manual_is_package_only():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/cd.yml").read_text()
    assert "github.event.workflow_run.head_sha || github.sha" in workflow
    assert "github.event.workflow_run.event == 'push'" in workflow
    assert "if: ${{ github.event_name == 'workflow_run' }}" in workflow
    assert "curl --fail" in workflow
