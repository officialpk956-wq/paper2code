"""Bounded local PostgreSQL stress test; no external grading provider."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, delete
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.models import DojoSubmission, Notification, Problem, User, UserAchievement, XPEvent
from backend.services.dojo_recording import grade_and_record
from backend.services.sandbox_admission import SandboxAdmission, SandboxBusy


def test_admission_rejects_and_releases():
    admission = SandboxAdmission(2)
    with admission.slot(), admission.slot():
        with pytest.raises(SandboxBusy):
            with admission.slot():
                pass
    with pytest.raises(ValueError, match="provider failure"):
        with admission.slot():
            raise ValueError("provider failure")
    with admission.slot(), admission.slot():
        pass


def test_postgres_stress_pool_release():
    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    engine = create_engine(url, pool_size=4, max_overflow=0, pool_timeout=5)
    key = uuid4().hex
    with Session(engine) as db:
        user = User(email=f"{key}@example.invalid", name="Phase14")
        db.add_all([user, Problem(id=key, difficulty="Easy", version=1)])
        db.commit()
        uid = user.id
    try:
        barrier = Barrier(16, timeout=15)

        def attempt(i):
            start = time.perf_counter()
            with Session(engine, autoflush=False) as db:

                def grader(*args, **kwargs):
                    assert not db.in_transaction()
                    barrier.wait()
                    time.sleep(0.05)
                    return {"passed": True, "time_ms": i}

                grade_and_record(db, uid, db.get(Problem, key), "test", grader=grader)
            return time.perf_counter() - start

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as pool:
            durations = sorted(pool.map(attempt, range(64)))
        elapsed = time.perf_counter() - start
        print(
            f"64 submissions; 16 concurrent; pool=4; throughput={64 / elapsed:.1f}/s; p50={durations[31] * 1000:.1f}ms; p95={durations[60] * 1000:.1f}ms; max={durations[-1] * 1000:.1f}ms"
        )
        with Session(engine) as db:
            assert db.query(DojoSubmission).filter_by(user_id=uid).count() == 64
            assert db.query(DojoSubmission).filter_by(user_id=uid, is_best=True).one().time_ms == 0
            assert db.query(XPEvent).filter_by(user_id=uid, action="dojo.solved.easy").count() == 64
        assert engine.pool.checkedout() == 0
    finally:
        with Session(engine) as db:
            for model in (Notification, UserAchievement, XPEvent, DojoSubmission):
                db.execute(delete(model).where(model.user_id == uid))
            db.execute(delete(User).where(User.id == uid))
            db.execute(delete(Problem).where(Problem.id == key))
            db.commit()
        engine.dispose()
