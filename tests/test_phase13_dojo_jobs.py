from datetime import timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import Base, DojoSubmission, Problem, Task, TaskOutbox, User
from backend.services.dojo_jobs import SubmissionConflict, enqueue, execute, response
from backend.services.task_outbox import dispatch_pending
from backend.services.worker_leases import LEASE, claim, fenced_update, recover_expired, utcnow


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine, autoflush=False) as db:
        db.add_all(
            [
                User(id=1, email="one@example.invalid", name="one"),
                User(id=2, email="two@example.invalid", name="two"),
                Problem(id="p", version=1, difficulty="Easy"),
            ]
        )
        db.commit()
        yield db
    engine.dispose()


def grade(*args, **kwargs):
    return {"passed": True, "time_ms": 3}


def test_replay_and_conflict(db):
    p = db.get(Problem, "p")
    task, created = enqueue(db, 1, p, "code", key="key")
    assert created
    assert enqueue(db, 1, p, "code", key="key")[0].id == task.id
    with pytest.raises(SubmissionConflict):
        enqueue(db, 1, p, "changed", key="key")
    assert enqueue(db, 2, p, "code", key="key")[0].id != task.id
    execute(db, task.id, "wrong", grader=grade)
    execute(db, task.id, "wrong", grader=grade)
    assert db.query(DojoSubmission).one().code == "code"
    assert db.get(User, 1).points == 50
    assert db.get(TaskOutbox, task.id).args[0] is None
    assert response(enqueue(db, 1, p, "code", key="key")[0])["status"] == "completed"


def test_recover_and_dispatch(db, monkeypatch):
    task, _ = enqueue(db, 1, db.get(Problem, "p"), "code", key="key")
    now = utcnow()
    old = claim(db, task.id, now=now)
    later = now + LEASE + timedelta(seconds=1)
    assert recover_expired(db, now=later)["recovered"] == 1
    assert not fenced_update(db, task.id, old, now=later, status="completed")
    calls = []
    monkeypatch.setattr(
        "backend.services.task_outbox.publish_dojo", lambda tid, args: calls.append(tid)
    )
    assert dispatch_pending(db) == 1
    assert calls == [task.id]
    execute(db, task.id, "", grader=grade)
    assert db.query(DojoSubmission).count() == 1


def test_exhausted_recovery_scrubs(db):
    task, _ = enqueue(db, 1, db.get(Problem, "p"), "code", key="key")
    now = utcnow()
    claim(db, task.id, now=now)
    assert (
        recover_expired(db, now=now + LEASE + timedelta(seconds=1), max_recoveries=0)["failed"] == 1
    )
    assert db.get(Task, task.id).status == "failed"
    assert db.get(TaskOutbox, task.id).args[0] is None


def test_postgres_duplicate_requests_and_worker_claims():
    import os
    from concurrent.futures import ThreadPoolExecutor
    from uuid import uuid4

    from sqlalchemy import delete
    from sqlalchemy.engine import make_url

    from backend.models import Notification, UserAchievement, XPEvent

    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    engine = create_engine(url)
    key = uuid4().hex
    with Session(engine) as db:
        user = User(email=f"{key}@example.invalid", name="Phase13")
        db.add_all([user, Problem(id=key, version=1, difficulty="Easy")])
        db.commit()
        uid = user.id
    try:

        def request(_):
            with Session(engine, autoflush=False) as db:
                task, created = enqueue(db, uid, db.get(Problem, key), "code", key=key)
                return task.id, created

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(request, range(24)))
        assert len({tid for tid, _ in results}) == 1
        assert sum(created for _, created in results) == 1
        tid = results[0][0]
        with Session(engine) as db:
            old = claim(db, tid, now=utcnow() - LEASE - timedelta(seconds=1))
            assert recover_expired(db)["recovered"] >= 1
            assert not fenced_update(db, tid, old, status="completed")

        def worker(_):
            with Session(engine, autoflush=False) as db:
                execute(db, tid, "", grader=grade)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(24)))
        with Session(engine) as db:
            assert db.query(DojoSubmission).filter_by(user_id=uid).count() == 1
            assert db.query(XPEvent).filter_by(user_id=uid, action="dojo.solved.easy").count() == 1
            assert db.get(Task, tid).status == "completed"
            assert db.get(TaskOutbox, tid).args[0] is None
    finally:
        with Session(engine) as db:
            for model in (Notification, UserAchievement, XPEvent, DojoSubmission, Task):
                db.execute(delete(model).where(model.user_id == uid))
            db.execute(delete(User).where(User.id == uid))
            db.execute(delete(Problem).where(Problem.id == key))
            db.commit()
        engine.dispose()
