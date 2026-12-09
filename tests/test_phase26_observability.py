import json
import logging
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from backend.logging_config import JSONFormatter, RequestIDMiddleware, method_label
from backend.middleware.metrics import PrometheusMiddleware, metrics_endpoint


def test_phase26_correlation(caplog):
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    @app.get('/items/{item}')
    def item(item: str, request: Request):
        return {'id': request.state.request_id, 'trace': request.state.trace_id}
    with caplog.at_level(logging.INFO):
        response = TestClient(app).get('/items/private-secret', headers={'X-Trace-ID':'untrusted-secret'})
    rid = response.headers['X-Request-ID']
    assert rid == response.headers['X-Trace-ID'] == response.json()['id'] == response.json()['trace']
    record = next(r for r in caplog.records if r.msg == 'request_completed')
    data = json.loads(JSONFormatter().format(record))
    assert data['route'] == '/items/{item}' and data['status_code'] == 200
    assert 'private-secret' not in str(data) and 'untrusted-secret' not in str(data)
    assert method_label('arbitrary') == 'OTHER'


def test_phase26_metrics_auth(monkeypatch):
    from backend.middleware import metrics as middleware
    if not middleware._PROMETHEUS_AVAILABLE:
        monkeypatch.setattr(middleware, "_PROMETHEUS_AVAILABLE", True)
        monkeypatch.setattr(middleware, "generate_latest", lambda: b"# test registry\n", raising=False)
        monkeypatch.setattr(middleware, "CONTENT_TYPE_LATEST", "text/plain", raising=False)
    from backend.services import operational_metrics
    monkeypatch.setattr(operational_metrics, 'exposition', lambda: b'# durable test\n')
    monkeypatch.setenv('ENVIRONMENT','production')
    monkeypatch.delenv('METRICS_SCRAPE_TOKEN', raising=False)
    app = FastAPI()
    @app.get('/metrics')
    def metrics(request: Request): return metrics_endpoint(request)
    client = TestClient(app)
    assert client.get('/metrics').status_code == 403
    monkeypatch.setenv('METRICS_SCRAPE_TOKEN','synthetic-test-token')
    assert client.get('/metrics').status_code == 403
    assert client.get('/metrics',headers={'Authorization':'Bearer wrong'}).status_code == 403
    result = client.get('/metrics',headers={'Authorization':'Bearer synthetic-test-token'})
    assert result.status_code == 200 and '# durable test' in result.text


def test_phase26_durable_snapshot():
    from datetime import datetime, timezone, timedelta
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from backend.models import Task, TaskOutbox, UsageLog
    from backend.services.operational_metrics import snapshot
    engine = create_engine('sqlite:///:memory:')
    for model in (Task, TaskOutbox, UsageLog):
        model.__table__.create(engine)
    now = datetime.now(timezone.utc)
    with Session(engine) as db:
        db.add(Task(id='test', type='paper',status='pending'))
        db.add(TaskOutbox(task_id='test',args={},created_at=(now-timedelta(minutes=10)).replace(tzinfo=None)))
        db.add(UsageLog(action='test', prompt_tokens=10,completion_tokens=5,cost_usd=.002,outcome='success',finished_at=now))
        db.commit()
        values = snapshot(db, now)
        assert values['p2c_pending_tasks'] == values['p2c_outbox_unpublished'] == 1
        assert values['p2c_outbox_oldest_pending_seconds'] == 600
        assert values['p2c_llm_calls_24h'] == 1 and values['p2c_llm_accounted_tokens_24h'] == 15
        assert values['p2c_llm_recorded_cost_usd_24h'] == .002
    engine.dispose()



def test_phase26_resource_limits():
    from backend.services.operational_metrics import resource_limits
    assert resource_limits({}) == {}
    assert resource_limits({'P2C_API_MEMORY_LIMIT_BYTES':'nan','P2C_API_CPU_LIMIT_CORES':'0'}) == {}
    assert resource_limits({'P2C_API_MEMORY_LIMIT_BYTES':'536870912','P2C_API_CPU_LIMIT_CORES':'1'}) == {
        'p2c_api_memory_limit_bytes':536870912, 'p2c_api_cpu_limit_cores':1}
