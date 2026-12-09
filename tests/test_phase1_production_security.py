from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, inspect

from backend.models import Task
from backend.modules.security.redis_tls import secure_redis_url
from backend.modules.security.schema_readiness import validate_schema_readiness


def test_tls_cannot_be_disabled():
    url = secure_redis_url("rediss://:fake@example.invalid/0?ssl_cert_reqs=CERT_NONE")
    assert "ssl_cert_reqs=required" in url
    assert "ssl_check_hostname=true" in url
    assert "CERT_NONE" not in url
    assert secure_redis_url("redis://localhost/0") == "redis://localhost/0"


def test_schema_gate_does_not_mutate():
    engine = create_engine("sqlite:///:memory:")
    with pytest.raises(RuntimeError, match="Database migration required"):
        validate_schema_readiness(engine)
    assert inspect(engine).get_table_names() == []
    engine.dispose()


def test_task_stream_owner_only(auth_client, db_session):
    task = Task(type="paper.codegen", user_id=2, status="completed", result={"code": "private"})
    db_session.add(task)
    db_session.commit()
    response = auth_client.get(f"/api/tasks/{task.id}/stream")
    assert response.status_code == 404
    assert "private" not in response.text


def test_task_stream_completed_terminates(auth_client, db_session):
    task = Task(type="paper.codegen", user_id=1, status="completed", result={"stage": "complete"})
    db_session.add(task)
    db_session.commit()
    task_id = task.id
    with patch("backend.database.SessionLocal", return_value=db_session):
        response = auth_client.get(f"/api/tasks/{task_id}/stream")
    assert response.status_code == 200
    assert '"status": "completed"' in response.text


def test_e2b_probe_requires_auth(client):
    assert client.get("/api/health/e2b").status_code == 401


def test_e2b_probe_requires_admin(auth_client):
    assert auth_client.get("/api/health/e2b").status_code == 403


def test_health_db_redacts_error(client):
    with patch(
        "backend.routers.health.ping_db",
        return_value={"ok": False, "url": "SECRET", "error": "SECRET"},
    ):
        response = client.get("/api/health/db")
    assert response.status_code == 503
    assert "SECRET" not in response.text
