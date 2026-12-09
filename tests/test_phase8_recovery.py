from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import Base, TaskOutbox
from backend.repositories.task_repository import TaskRepository
from backend.services.task_outbox import dispatch_pending


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_failed_first_message_does_not_starve_newer_jobs(db):
    repo = TaskRepository(db)
    first = repo.create("paper.codegen", dispatch_args=["first"]).id
    second = repo.create("paper.codegen", dispatch_args=["second"]).id
    db.get(TaskOutbox, first).created_at = datetime(2020, 1, 1)
    db.commit()
    publisher = Mock(side_effect=ConnectionError)
    assert dispatch_pending(db, limit=1, publisher=publisher) == 0
    publisher.assert_called_once_with(first, ["first"])
    publisher.reset_mock(side_effect=True)
    assert dispatch_pending(db, limit=1, publisher=publisher) == 1
    publisher.assert_called_once_with(second, ["second"])


def test_lost_published_message_recovered_only_while_pending(db):
    repo = TaskRepository(db)
    pending = repo.create("paper.codegen", dispatch_args=["pending"]).id
    running = repo.create("paper.codegen", dispatch_args=["running"]).id
    fresh = repo.create("paper.codegen", dispatch_args=["fresh"]).id
    now = datetime(2026, 12, 7, 10)
    for task_id in (pending, running, fresh):
        db.get(TaskOutbox, task_id).published_at = (
            now - timedelta(hours=2) if task_id != fresh else now
        )
    db.commit()
    assert repo.set_running(running)
    publisher = Mock()
    assert dispatch_pending(db, publisher=publisher, now=now) == 1
    publisher.assert_called_once_with(pending, ["pending"])


def test_outbox_snapshot_excludes_terminal_jobs_and_payloads(db):
    from backend.services.task_outbox import outbox_health

    repo = TaskRepository(db)
    pending = repo.create("paper.codegen", dispatch_args=["secret"]).id
    complete = repo.create("paper.codegen", dispatch_args=["secret"]).id
    assert repo.set_running(complete)
    assert repo.set_complete(complete, {})
    now = datetime(2026, 12, 7, 10)
    db.get(TaskOutbox, pending).created_at = now - timedelta(minutes=5)
    db.commit()
    assert outbox_health(db, now=now) == {
        "pending": 1,
        "unpublished": 1,
        "oldest_pending_seconds": 300,
    }
