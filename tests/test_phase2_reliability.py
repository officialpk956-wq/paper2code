from unittest.mock import patch

from backend.models import TaskOutbox
from backend.repositories.task_repository import TaskRepository
from backend.services.task_outbox import dispatch_pending


def test_duplicate_claim_and_terminal_state(db_session):
    repo = TaskRepository(db_session)
    task = repo.create("paper.codegen")
    assert repo.set_running(task.id)
    assert not repo.set_running(task.id)
    assert repo.set_complete(task.id, {"paper_id": 1})
    assert not repo.set_failed(task.id, "late failure")
    assert not repo.set_running(task.id)
    assert repo.get(task.id).status == "completed"


def test_retry_can_be_claimed_once(db_session):
    repo = TaskRepository(db_session)
    task = repo.create("paper.codegen")
    assert repo.set_running(task.id)
    assert repo.set_retrying(task.id, "retry")
    assert repo.set_running(task.id)
    assert not repo.set_running(task.id)


def test_outbox_recovers_broker_failure(db_session):
    repo = TaskRepository(db_session)
    task = repo.create("paper.codegen", dispatch_args=["r2://papers/example.pdf"])
    with patch("backend.services.task_outbox.publish_paper", side_effect=ConnectionError):
        assert dispatch_pending(db_session) == 0
    assert db_session.get(TaskOutbox, task.id).published_at is None
    with patch("backend.services.task_outbox.publish_paper") as publish:
        assert dispatch_pending(db_session) == 1
        assert dispatch_pending(db_session) == 0
    publish.assert_called_once_with(task.id, ["r2://papers/example.pdf"])
