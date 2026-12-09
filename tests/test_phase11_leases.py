from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import Base, Task, TaskOutbox
from backend.repositories.task_repository import TaskRepository
from backend.services.worker_leases import (
    LeaseLost,
    claim,
    fenced_update,
    heartbeat,
    recover_expired,
)


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_expired_worker_cannot_publish(db):
    now = datetime(2026, 12, 8)
    task_id = TaskRepository(db).create("paper.codegen", dispatch_args=["r2://papers/test.pdf"]).id
    old = claim(db, task_id, now=now)
    assert old and not claim(db, task_id, now=now)
    heartbeat(db, task_id, old, "generating", now=now + timedelta(minutes=10))
    assert recover_expired(db, now=now + timedelta(minutes=16))["recovered"] == 0
    later = now + timedelta(minutes=26)
    assert recover_expired(db, now=later)["recovered"] == 1
    assert db.get(TaskOutbox, task_id).published_at is None
    new = claim(db, task_id, now=later)
    assert new != old
    assert not fenced_update(db, task_id, old, now=later, status="completed")
    with pytest.raises(LeaseLost):
        heartbeat(db, task_id, old, now=later)
    assert fenced_update(
        db, task_id, new, now=later, status="completed", lease_token=None, lease_until=None
    )
    assert db.get(Task, task_id).status == "completed"


def test_local_input_and_recovery_limit(db):
    now = datetime(2026, 12, 8)
    repo = TaskRepository(db)
    local = repo.create("paper.codegen", dispatch_args=["local.pdf"]).id
    durable = repo.create("paper.codegen", dispatch_args=["r2://papers/test.pdf"]).id
    for task_id in (local, durable):
        assert claim(db, task_id, now=now)
    later = now + timedelta(minutes=16)
    assert recover_expired(db, now=later, max_recoveries=0) == {"recovered": 0, "failed": 2}
    assert db.get(Task, local).status == "failed"
    assert db.get(Task, durable).status == "failed"


def test_postgres_fenced_claim():
    import os
    from concurrent.futures import ThreadPoolExecutor

    from sqlalchemy import delete
    from sqlalchemy.engine import make_url

    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    engine = create_engine(url)
    now = datetime(2026, 12, 8)
    with Session(engine) as db:
        task_id = (
            TaskRepository(db)
            .create("paper.codegen", dispatch_args=["r2://papers/lease-test.pdf"])
            .id
        )
    try:

        def attempt(_):
            with Session(engine) as db:
                return claim(db, task_id, now=now)

        with ThreadPoolExecutor(max_workers=8) as pool:
            tokens = [token for token in pool.map(attempt, range(40)) if token]
        assert len(tokens) == 1
        later = now + timedelta(minutes=16)
        with Session(engine) as db:
            assert recover_expired(db, now=later)["recovered"] >= 1
            fresh = claim(db, task_id, now=later)
            assert fresh and fresh != tokens[0]
            assert not fenced_update(db, task_id, tokens[0], now=later, status="completed")
            assert fenced_update(
                db,
                task_id,
                fresh,
                now=later,
                status="completed",
                lease_token=None,
                lease_until=None,
            )
    finally:
        with Session(engine) as db:
            db.execute(delete(Task).where(Task.id == task_id))
            db.commit()
        engine.dispose()
