"""Opt-in disposable PostgreSQL acceptance test; never targets a remote database."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.models import Task
from backend.modules.security.schema_readiness import validate_schema_readiness
from backend.repositories.task_repository import TaskRepository


def test_postgres_migrated_concurrent_claim():
    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    engine = create_engine(url)
    validate_schema_readiness(engine)
    with Session(engine) as db:
        task_id = TaskRepository(db).create("acceptance.test").id
    try:

        def claim(_):
            with Session(engine) as db:
                return TaskRepository(db).set_running(task_id)

        with ThreadPoolExecutor(max_workers=8) as pool:
            assert sum(pool.map(claim, range(100))) == 1
    finally:
        with Session(engine) as db:
            db.query(Task).filter_by(id=task_id).delete()
            db.commit()
        engine.dispose()


def test_postgres_concurrent_paper_challenge_rewards(monkeypatch):
    """All simultaneous successful executions produce exactly one first-pass reward."""
    from threading import Barrier
    from uuid import uuid4

    from backend.models import (
        Paper,
        PaperChallenge,
        PaperChallengePart,
        PaperPartSubmission,
        User,
        XPEvent,
    )
    from backend.routers import paper_challenges as routes
    from backend.services.sandbox_admission import SandboxAdmission

    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    engine = create_engine(url)
    validate_schema_readiness(engine)
    count = 4
    barrier = Barrier(count)

    def execute(**kwargs):
        barrier.wait(timeout=15)
        return {"passed": True, "exit_code": 0, "time_ms": 10}

    monkeypatch.setattr(routes, "run_code_in_sandbox", execute)
    monkeypatch.setattr(routes, "admission", SandboxAdmission(count))
    with Session(engine) as db:
        user = User(email=f"phase2-{uuid4()}@example.test", name="Acceptance learner")
        paper = Paper(title="Synthetic concurrent challenge", visibility="public")
        db.add_all([user, paper])
        db.flush()
        challenge = PaperChallenge(paper_id=paper.id, title="Concurrency", is_published=True)
        db.add(challenge)
        db.flush()
        part = PaperChallengePart(
            challenge_id=challenge.id,
            title="Part",
            description_md="Synthetic",
            starter_code="pass",
            test_code="assert True",
            xp_reward=50,
        )
        db.add(part)
        db.flush()
        uid, pid, cid, part_id = user.id, paper.id, challenge.id, part.id
        db.commit()
    try:

        def submit(_):
            with Session(engine) as db:
                return routes.run_challenge_part.__wrapped__(
                    request=None,
                    paper_id=pid,
                    challenge_id=cid,
                    part_id=part_id,
                    payload=routes.RunCodeRequest(code="pass"),
                    current_user=db.get(User, uid),
                    db=db,
                )

        with ThreadPoolExecutor(max_workers=count) as pool:
            results = list(pool.map(submit, range(count)))
        assert all(result["passed"] for result in results)
        assert sorted(result["xp_earned"] for result in results) == [0, 0, 0, 50]
        with Session(engine) as db:
            assert db.get(User, uid).points == 50
            assert (
                db.query(PaperPartSubmission).filter_by(user_id=uid, part_id=part_id).count()
                == count
            )
            assert (
                db.query(PaperPartSubmission)
                .filter_by(user_id=uid, part_id=part_id, is_best=True)
                .count()
                == 1
            )
            assert db.query(XPEvent).filter_by(user_id=uid, action="paper.part.solved").count() == 1
    finally:
        with Session(engine) as db:
            db.query(Paper).filter_by(id=pid).delete()
            db.query(User).filter_by(id=uid).delete()
            db.commit()
        engine.dispose()
