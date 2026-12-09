"""Offline HTTP acceptance: real routers and persistence, fake external dependencies."""
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import get_db
from backend.dependencies import get_current_user
from backend.models import Base, TaskOutbox, User
from backend.repositories.task_repository import TaskRepository
from backend.routers import health, tasks
from backend.services.task_outbox import dispatch_pending
from backend.services.worker_leases import LEASE, claim, fenced_update, recover_expired, utcnow


@pytest.fixture
def harness(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'acceptance.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add_all([User(id=1, name="Owner", email="owner@example.invalid"),
                    User(id=2, name="Other", email="other@example.invalid")])
        db.commit()
    app = FastAPI()
    app.include_router(tasks.router)
    app.include_router(health.router)
    def session():
        with factory() as db:
            yield db
    app.dependency_overrides[get_db] = session
    monkeypatch.setattr("backend.database.SessionLocal", factory)
    redis = Mock()
    monkeypatch.setitem(sys.modules, "backend.redis_config", SimpleNamespace(session_redis=redis))
    with TestClient(app) as client:
        yield app, client, factory, redis
    engine.dispose()


def login(app, user_id, admin=False):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=user_id, is_admin=admin)


def test_http_task_recovery_and_authorization(harness):
    app, client, factory, _ = harness
    with factory() as db:
        task_id = TaskRepository(db).create("paper.codegen", 1, dispatch_args=["r2://synthetic.pdf"]).id
        publisher = Mock(side_effect=ConnectionError("broker unavailable"))
        assert dispatch_pending(db, publisher=publisher) == 0
        assert db.get(TaskOutbox, task_id).published_at is None
        publisher.side_effect = None
        assert dispatch_pending(db, publisher=publisher) == 1
        assert dispatch_pending(db, publisher=publisher) == 0
    url = f"/api/tasks/{task_id}"
    assert client.get(url).status_code == 401
    login(app, 2)
    assert client.get(url).status_code == 403
    assert client.get(url + "/stream").status_code == 404
    login(app, 1)
    assert client.get(url).json()["status"] == "pending"
    with factory() as db:
        now = utcnow()
        old = claim(db, task_id, now=now)
        assert old
        assert claim(db, task_id, now=now) is None
        later = now + LEASE + timedelta(seconds=1)
        assert recover_expired(db, now=later)["recovered"] == 1
        assert not fenced_update(db, task_id, old, now=later, status="completed")
        assert dispatch_pending(db, publisher=publisher) == 1
        new = claim(db, task_id, now=later)
        assert new and new != old
        assert fenced_update(db, task_id, new, now=later, status="completed", result={"paper_id": 42}, lease_token=None, lease_until=None)
    payload = client.get(url).json()
    assert payload["status"] == "completed" and payload["result"] == {"paper_id": 42}
    assert "lease_token" not in payload and "request_key" not in payload
    stream = client.get(url + "/stream")
    assert stream.status_code == 200 and '"status": "completed"' in stream.text
    login(app, 2, admin=True)
    assert client.get(url).status_code == 200


def test_readiness_failure_and_recovery(harness):
    app, client, _, redis = harness
    assert client.get("/api/health/ready").status_code == 200
    redis.ping.side_effect = ConnectionError("credential-bearing secret")
    response = client.get("/api/health/ready")
    assert response.status_code == 503 and response.json() == {"ready": False}
    assert client.get("/api/health/live").status_code == 200
    redis.ping.side_effect = None
    assert client.get("/api/health/ready").status_code == 200
    def broken_db():
        yield SimpleNamespace(execute=Mock(side_effect=ConnectionError("db failed")))
    app.dependency_overrides[get_db] = broken_db
    assert client.get("/api/health/ready").status_code == 503
    assert client.get("/api/health/live").status_code == 200
