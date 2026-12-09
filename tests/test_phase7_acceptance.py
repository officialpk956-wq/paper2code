from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import Base, TaskOutbox
from backend.repositories.task_repository import TaskRepository
from backend.services.task_outbox import dispatch_pending


@pytest.fixture
def isolated_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        yield db
    engine.dispose()


def test_broker_outage_then_recovery(isolated_db):
    repo = TaskRepository(isolated_db)
    task_id = repo.create("paper.codegen", dispatch_args=["synthetic.pdf"]).id
    publisher = Mock(side_effect=ConnectionError)
    assert dispatch_pending(isolated_db, publisher=publisher) == 0
    assert isolated_db.get(TaskOutbox, task_id).published_at is None
    publisher.side_effect = None
    assert dispatch_pending(isolated_db, publisher=publisher) == 1
    assert dispatch_pending(isolated_db, publisher=publisher) == 0
    assert repo.set_running(task_id)
    assert not repo.set_running(task_id)
    assert repo.set_complete(task_id, {"paper_id": 123})
    assert not repo.set_failed(task_id, "late failure")


def test_transaction_rollback_preserves_running_state(isolated_db):
    repo = TaskRepository(isolated_db)
    task_id = repo.create("paper.codegen").id
    assert repo.set_running(task_id)
    assert repo.set_complete(task_id, {"paper_id": 123}, commit=False)
    isolated_db.rollback()
    assert repo.get(task_id).status == "running"
    assert repo.set_retrying(task_id, "retry")
    assert repo.set_running(task_id)
    assert not repo.set_running(task_id)


def test_confirmation_identity_and_duplicate_rollback(isolated_db):
    from sqlalchemy.exc import IntegrityError

    from backend.models import Task
    from backend.services.upload_idempotency import (
        confirmation_key,
        confirmation_response,
        find_confirmation,
    )

    key = confirmation_key(7, "papers/example.pdf")
    assert key != confirmation_key(8, "papers/example.pdf")
    repo = TaskRepository(isolated_db)
    task = repo.create("paper.codegen", 7, request_key=key, dispatch_args=["example.pdf"])
    task_id = task.id
    assert confirmation_response(find_confirmation(isolated_db, 7, key))["task_id"] == task_id
    assert find_confirmation(isolated_db, 8, key) is None
    with pytest.raises(IntegrityError):
        repo.create("paper.codegen", 7, request_key=key, dispatch_args=["example.pdf"])
    isolated_db.rollback()
    assert isolated_db.query(Task).count() == 1
    assert isolated_db.query(TaskOutbox).count() == 1
