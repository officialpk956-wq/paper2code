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
