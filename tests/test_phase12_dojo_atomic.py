import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import (
    Achievement,
    Base,
    DojoSubmission,
    Notification,
    Problem,
    User,
    UserAchievement,
    XPEvent,
)
from backend.repositories.task_repository import TaskRepository
from backend.services.dojo_recording import grade_and_record


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine, autoflush=False) as session:
        session.add_all(
            [
                User(id=1, email="test@example.invalid", name="Test"),
                Problem(id="p", difficulty="Easy", version=1),
                Achievement(slug="first-solve", title="First", category="Learning", xp_reward=50),
            ]
        )
        session.commit()
        yield session
    engine.dispose()


def record(db, time=10, passed=True, **kwargs):
    return grade_and_record(
        db,
        1,
        db.get(Problem, "p"),
        "code",
        grader=lambda *a, **k: {"passed": passed, "time_ms": time},
        **kwargs,
    )


def test_success_and_best(db):
    record(db)
    record(db, time=None)
    record(db, time=5)
    record(db, passed=False)
    assert db.get(User, 1).points == 205
    assert db.get(User, 1).weekly_points == 205
    assert db.query(XPEvent).count() == 5
    assert db.query(UserAchievement).count() == 1
    assert db.query(Notification).count() == 1
    assert db.query(DojoSubmission).filter_by(is_best=True).one().time_ms == 5
    assert db.get(Problem, "p").acceptance_rate == 1


def test_failure_rolls_back_everything(db, monkeypatch):
    def fail(*args):
        raise RuntimeError("forced late failure")

    monkeypatch.setattr("backend.services.dojo_recording._update_acceptance_rate", fail)
    with pytest.raises(RuntimeError, match="forced late failure"):
        record(db)
    assert db.get(User, 1).points == 0
    assert db.get(User, 1).streak == 0
    for model in (DojoSubmission, XPEvent, UserAchievement, Notification):
        assert db.query(model).count() == 0


def test_task_completion_atomic(db):
    repo = TaskRepository(db)
    task_id = repo.create("dojo.grade").id
    assert repo.set_running(task_id)
    result = record(db, commit=False)
    assert not repo.set_complete("missing", result, commit=False)
    db.rollback()
    assert db.query(DojoSubmission).count() == 0
    result = record(db, commit=False)
    assert repo.set_complete(task_id, result, commit=False)
    db.commit()
    assert db.query(DojoSubmission).count() == 1
    assert not repo.set_running(task_id)


def test_postgres_concurrent_grading():
    import os
    from concurrent.futures import ThreadPoolExecutor
    from uuid import uuid4

    from sqlalchemy import delete
    from sqlalchemy.engine import make_url

    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    engine = create_engine(url)
    key = uuid4().hex
    with Session(engine) as db:
        user = User(email=f"{key}@example.invalid", name="Phase12")
        db.add_all([user, Problem(id=key, difficulty="Easy", version=1)])
        db.commit()
        uid = user.id
    try:

        def attempt(i):
            with Session(engine, autoflush=False) as db:
                grade_and_record(
                    db,
                    uid,
                    db.get(Problem, key),
                    "test",
                    grader=lambda *a, **k: {"passed": True, "time_ms": i},
                )

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(attempt, range(8)))
        with Session(engine) as db:
            assert db.query(DojoSubmission).filter_by(user_id=uid).count() == 8
            assert db.query(DojoSubmission).filter_by(user_id=uid, is_best=True).one().time_ms == 0
            events = db.query(XPEvent).filter_by(user_id=uid).all()
            assert sum(e.amount for e in events if e.action == "dojo.solved.easy") == 400
            assert db.get(User, uid).points == sum(e.amount for e in events)
            assert db.get(Problem, key).acceptance_rate == 1
    finally:
        with Session(engine) as db:
            for model in (Notification, UserAchievement, XPEvent, DojoSubmission):
                db.execute(delete(model).where(model.user_id == uid))
            db.execute(delete(User).where(User.id == uid))
            db.execute(delete(Problem).where(Problem.id == key))
            db.commit()
        engine.dispose()
