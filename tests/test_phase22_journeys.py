"""Phase 22: strict multi-request HTTP journeys with real JWT and durable storage."""
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import get_db
from backend.models import Base, DojoSubmission, Paper, Problem, User
from backend.modules.auth.api.v1 import router as auth_router
from backend.modules.auth.services.email_service import EmailService
from backend.modules.security.http_limiter import limiter
from backend.routers import dojo, papers, papers_pipeline, tasks


@pytest.fixture
def journey(tmp_path, monkeypatch, request):
    import os
    from sqlalchemy import text
    from sqlalchemy.engine import make_url
    base = None
    if getattr(request, 'param', None) == 'postgres':
        dsn = os.getenv('P2C_CI_POSTGRES_URL')
        if not dsn:
            pytest.skip('Disposable PostgreSQL not configured')
        url = make_url(dsn)
        assert url.host == '127.0.0.1' and url.database == 'p2c_ci'
        schema = 'phase22_' + uuid4().hex
        base = create_engine(url)
        with base.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        engine = create_engine(url, pool_size=4, max_overflow=0, pool_timeout=10, connect_args={'options': f'-csearch_path={schema}'})
    else:
        engine = create_engine(f"sqlite:///{tmp_path / 'journey.db'}")
    def cleanup():
        engine.dispose()
        if base is not None:
            with base.begin() as connection:
                connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
            base.dispose()
    request.addfinalizer(cleanup)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    sent = {}
    monkeypatch.setattr(EmailService, 'send_verification_email', lambda email, token: sent.update({email: token}))
    monkeypatch.setattr('backend.services.analytics_service.track', Mock())
    monkeypatch.setattr('backend.modules.auth.middleware.rate_limit._redis_client', None)
    monkeypatch.setattr('backend.modules.auth.middleware.rate_limit._in_memory_store', {})
    monkeypatch.setenv('ALLOWLIST_EMAILS', '')
    monkeypatch.setenv('DOJO_SYNC_GRADING', 'true')
    monkeypatch.setattr('backend.services.dojo_grading.grade', lambda *a, **kw: {'passed': True, 'time_ms': 3})
    monkeypatch.setattr(limiter, 'enabled', False)
    app = FastAPI()
    for router in (auth_router, dojo.router, papers.router, papers_pipeline.router, tasks.router):
        app.include_router(router)
    app.state.limiter = limiter
    def db():
        with factory() as session:
            yield session
    app.dependency_overrides[get_db] = db
    with TestClient(app) as client:
        yield client, factory, sent, engine


def account(client, sent):
    email = f'{uuid4().hex}@example.com'
    password = 'SyntheticPassword123!'
    r = client.post('/api/auth/register', json={'email': email, 'name': 'Test User', 'password': password})
    assert r.status_code == 201, r.text
    uid = r.json()['id']
    token = sent[email]
    assert client.post('/api/auth/verify-email', json={'token': token}).status_code == 200
    assert client.post('/api/auth/verify-email', json={'token': token}).status_code == 400
    r = client.post('/api/auth/login', data={'username': email, 'password': password})
    assert r.status_code == 200, r.text
    return uid, email, r.json()


def bearer(tokens):
    return {'Authorization': 'Bearer ' + tokens['access_token']}


def test_phase22_session_journey(journey):
    client, factory, sent, engine = journey
    uid, email, tokens = account(client, sent)
    assert client.get('/api/auth/me').status_code == 401
    assert client.get('/api/auth/me', headers=bearer(tokens)).json()['email'] == email
    r = client.post('/api/auth/refresh', json={'refresh_token': tokens['refresh_token']})
    assert r.status_code == 200, r.text
    rotated = r.json()
    assert rotated['refresh_token'] != tokens['refresh_token']
    assert client.post('/api/auth/logout-all', headers=bearer(rotated)).status_code == 200
    assert client.get('/api/auth/me', headers=bearer(rotated)).status_code == 401
    assert client.post('/api/auth/refresh', json={'refresh_token': rotated['refresh_token']}).status_code == 401
    engine.dispose()
    with factory() as db:
        assert db.get(User, uid).is_verified


def test_phase22_paper_and_dojo_journey(journey):
    client, factory, sent, engine = journey
    uid, _, owner = account(client, sent)
    other_id, _, other = account(client, sent)
    with factory() as db:
        paper = Paper(title='Synthetic private research paper', visibility='private', uploaded_by=uid)
        db.add_all([paper, Problem(id='phase22', difficulty='Easy', version=1)])
        db.commit()
        pid = paper.id
        before = db.get(User, uid).points or 0
    url = f'/api/papers/{pid}'
    assert client.get(url).status_code == 403
    assert client.get(url, headers=bearer(other)).status_code == 403
    r = client.get(url, headers=bearer(owner))
    assert r.status_code == 200, r.text
    assert r.json()['metadata']['id'] == pid
    headers = {**bearer(owner), 'Idempotency-Key': uuid4().hex}
    body = {'problem_id': 'phase22', 'code': 'print(42)'}
    r = client.post('/api/dojo/code-submissions', headers=headers, json=body)
    assert r.status_code == 200, r.text
    result = r.json()
    assert result['status'] == 'completed', result
    replay = client.post('/api/dojo/code-submissions', headers=headers, json=body)
    assert replay.status_code == 200 and replay.json() == result
    assert client.post('/api/dojo/code-submissions', headers=headers, json={**body, 'code': 'print(43)'}).status_code == 409
    engine.dispose()
    with factory() as db:
        assert db.query(DojoSubmission).filter_by(user_id=uid).count() == 1
        assert db.query(DojoSubmission).filter_by(user_id=other_id).count() == 0
        assert db.get(User, uid).points == before + 50


def test_phase22_upload_recovery_journey(journey, monkeypatch):
    from backend.models import TaskOutbox
    from backend.services.task_outbox import dispatch_pending
    from backend.services.worker_leases import claim, fenced_update
    client, factory, sent, _ = journey
    uid, _, owner = account(client, sent)
    _, _, other = account(client, sent)
    store = Mock(return_value='synthetic-test.pdf')
    monkeypatch.setattr('backend.services.storage_service.store_pdf', store)
    monkeypatch.setattr(papers_pipeline.generate_code_from_pdf_task, 'apply_async', Mock(side_effect=ConnectionError('broker down')))
    url = '/api/papers/upload'
    headers = bearer(owner)
    data = {'terms_accepted': 'true', 'visibility': 'private'}
    assert client.post(url, headers=headers, data=data, files={'file': ('fake.pdf', b'not a PDF', 'application/pdf')}).status_code == 400
    store.assert_not_called()
    response = client.post(url, headers=headers, data=data, files={'file': ('test.pdf', b'%PDF-1.4 synthetic', 'application/pdf')})
    assert response.status_code == 200, response.text
    status_url = response.json()['poll_url']
    task_id = response.json()['task_id']
    assert client.get(status_url, headers=headers).json()['status'] == 'pending'
    assert client.get(status_url, headers=bearer(other)).status_code == 403
    with factory() as db:
        assert db.get(TaskOutbox, task_id).published_at is None
        publish = Mock()
        assert dispatch_pending(db, publisher=publish) == 1
        assert dispatch_pending(db, publisher=publish) == 0
        token = claim(db, task_id)
        assert token
        assert fenced_update(db, task_id, token, status='completed', result={'synthetic': True}, lease_token=None, lease_until=None)
    assert client.get(status_url, headers=headers).json()['result'] == {'synthetic': True}


@pytest.mark.parametrize('journey', ['postgres'], indirect=True)
def test_phase22_postgres_journeys(journey, monkeypatch):
    test_phase22_session_journey(journey)
    test_phase22_paper_and_dojo_journey(journey)
    test_phase22_upload_recovery_journey(journey, monkeypatch)


def test_phase22_learning_and_tutor_journey(journey, monkeypatch):
    disable_network(monkeypatch)
    from backend.routers import learning, tutor
    from backend.models import LearnerProgress, TutorSessionRecord, TutorAnalytics
    from core.agents.agentic_tutor import AgenticTutor
    from backend.services.tutor_session_store import TutorSessionStore
    client, factory, sent, engine = journey
    client.app.include_router(learning.router)
    client.app.include_router(tutor.router)
    store = TutorSessionStore()
    store._redis = None
    monkeypatch.setattr(tutor, 'tutor_session_store', store)
    seen = []
    def answer(self, *, query, history, **kwargs):
        seen.append(list(history))
        return {'answer': 'Synthetic answer'}, history + [{'role': 'user', 'content': query}, {'role': 'assistant', 'content': 'Synthetic answer'}]
    monkeypatch.setattr(AgenticTutor, 'ask', answer)
    uid, _, owner = account(client, sent)
    other_id, _, other = account(client, sent)
    headers = {**bearer(owner), "X-Learner-ID": str(other_id)}
    with factory() as db:
        before = db.get(User, uid).points or 0
    url = '/api/progress/topic/phase22-topic'
    for status in ('in_progress', 'completed', 'completed'):
        r = client.post(url, headers=headers, json={'status': status})
        assert r.status_code == 200, r.text
    assert client.get('/api/progress/topic', headers=bearer(other)).json() == []
    body = {'context_type': 'architecture', 'context_data': {}, 'query': 'What is a tensor?'}
    r = client.post('/api/tutor/messages', headers=headers, json=body)
    assert r.status_code == 200, r.text
    sid = r.json()['session_id']
    r = client.post('/api/tutor/messages', headers=headers, json={**body, 'session_id': sid, 'query': 'Explain shape'})
    assert r.status_code == 200 and r.json()['session_id'] == sid, r.text
    r = client.post('/api/tutor/messages', headers=bearer(other), json={**body, 'session_id': sid})
    assert r.status_code == 200 and r.json()['session_id'] != sid, r.text
    assert [len(h) for h in seen] == [0, 2, 0]
    engine.dispose()
    with factory() as db:
        assert db.query(LearnerProgress).filter_by(learner_id=str(uid)).one().status == 'completed'
        assert db.get(User, uid).points == before + 50
        rec = db.query(TutorSessionRecord).filter_by(session_id=sid).one()
        assert rec.user_id == uid and len(rec.messages) == 4
        assert db.query(TutorAnalytics).filter_by(learner_id=str(uid)).one().question_count == 2
        assert db.query(TutorAnalytics).filter_by(learner_id=str(other_id)).one().question_count == 1


def disable_network(monkeypatch):
    import socket
    # No network at this provider-free boundary, including dependency telemetry.
    def denied(*args, **kwargs):
        raise OSError('Network disabled for deterministic PDF regression')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket.socket, 'connect_ex', denied)
    monkeypatch.setattr(socket, 'getaddrinfo', denied)


def test_phase22_pdf_source_and_codegen(monkeypatch):
    disable_network(monkeypatch)
    import fitz
    from backend.services.paper_ingestion_service import extract_raw_text
    from core.architecture_graph import ArchitectureGraph, GraphNode
    from core.codegen import get_pytorch_code
    with fitz.open() as doc:
        for text in ('Abstract\nA synthetic architecture with four input features and two outputs. The linear projection maps input features to output logits.', 'Method\nThe model applies a linear layer with four input features and two output features. The activation uses ReLU.'):
            page = doc.new_page()
            page.insert_textbox(fitz.Rect(40, 40, 550, 750), text, fontsize=11)
        pdf = doc.tobytes()
    raw, pages, method = extract_raw_text(pdf)
    assert len(pages) == 2 and 'four input features' in raw and 'ReLU' in pages[1]
    assert method in {'pdfplumber', 'pymupdf'}
    graph = ArchitectureGraph('SyntheticModel')
    graph.add_node(GraphNode('projection', 'linear', 'Projection', params={'in_features': 4, 'out_features': 2}))
    code = get_pytorch_code('SyntheticModel', graph)
    compile(code, '<synthetic-code>', 'exec')
    assert 'self.projection = nn.Linear(4, 2)' in code


def test_phase23_private_learning_isolation(journey, monkeypatch):
    disable_network(monkeypatch)
    from backend.routers import tutor, learning
    from backend.models import AssessmentAttempt, PaperModule
    from types import SimpleNamespace
    client, factory, sent, _ = journey
    client.app.include_router(tutor.router)
    client.app.include_router(learning.router)
    victim, _, _ = account(client, sent)
    caller, _, tokens = account(client, sent)
    with factory() as db:
        private = Paper(title='Private canary', abstract='Secret canary', visibility='private', uploaded_by=victim)
        public = Paper(title='Public paper', abstract='Public abstract', visibility='public', uploaded_by=victim)
        db.add_all([private, public]); db.flush()
        db.add(PaperModule(paper_id=private.id, layer_name='Private module', module_type='linear', explanation='Secret module'))
        db.add(AssessmentAttempt(learner_id=str(victim), assessment_type='architecture', architecture='Private weakness', is_correct=False))
        db.commit()
        tools = tutor._get_tutor_callbacks(db, SimpleNamespace(id=caller))
        assert tools['lookup_paper_section'](private.id) == 'Paper not found.'
        assert tools['lookup_paper_section'](public.id) == 'Public abstract'
        assert tools['lookup_paper_section'](public.id, 'uploaded_by') == 'Section not available.'
        assert tools['get_user_weak_topics'](victim) == 'No weak topics found.'
        assert tutor._get_tutor_callbacks(db, SimpleNamespace(id=victim))['lookup_paper_section'](private.id) == 'Secret canary'
        assert all(p['id'] != private.id for p in learning._fetch_all_papers_data(db))
        assert not tutor._fetch_adaptive_data(db, str(caller))[3]
    headers = {**bearer(tokens), 'X-Learner-ID': str(victim)}
    for url in ('/api/analytics/dashboard', '/api/tutor/learning-path'):
        assert client.get(url, headers={'X-Learner-ID': str(victim)}).status_code == 401
    response = client.get('/api/analytics/dashboard', headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()['assessment_performance']['total_attempts'] == 0


@pytest.mark.parametrize('journey', ['postgres'], indirect=True)
def test_phase25_concurrent_http(journey):
    import json
    import math
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from sqlalchemy import event

    client, factory, sent, engine = journey
    owner_id, _, owner = account(client, sent)
    other_id, _, other = account(client, sent)
    with factory() as db:
        paper = Paper(title='Phase25 synthetic private paper', visibility='private', uploaded_by=owner_id)
        db.add(paper); db.commit(); pid = paper.id
    peak = 0
    active = 0
    lock = Lock()
    @event.listens_for(engine, 'checkout')
    def checkout(*args):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
    @event.listens_for(engine, 'checkin')
    def checkin(*args):
        nonlocal active
        with lock:
            active -= 1
    def request(i):
        path, headers, expected = [
            ('/api/auth/me', bearer(owner), 200),
            ('/api/auth/me', bearer(other), 200),
            (f'/api/papers/{pid}', bearer(owner), 200),
            (f'/api/papers/{pid}', bearer(other), 403),
        ][i % 4]
        start = time.perf_counter()
        response = client.get(path, headers=headers)
        elapsed = (time.perf_counter() - start) * 1000
        assert response.status_code == expected
        if path == '/api/auth/me':
            assert response.json()['id'] == (owner_id if i % 4 == 0 else other_id)
        return elapsed
    reports = []
    for concurrency in (1, 4, 8, 16):
        start = time.perf_counter()
        cpu = time.process_time()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            durations = sorted(pool.map(request, range(64)))
        elapsed = time.perf_counter() - start
        reports.append({'concurrency': concurrency, 'requests': 64, 'requests_per_second': round(64 / elapsed, 2), 'p50_ms': round(durations[math.ceil(len(durations)*.5)-1], 2), 'p95_ms': round(durations[math.ceil(len(durations)*.95)-1], 2), 'max_ms': round(durations[-1], 2), 'process_cpu_seconds': round(time.process_time()-cpu, 3)})
        assert engine.pool.checkedout() == 0
    assert active == 0 and peak <= 4
    print('PHASE25_HTTP ' + json.dumps({'reports': reports, 'peak_connections': peak, 'unexpected_responses': 0}))


@pytest.mark.parametrize('journey', ['postgres'], indirect=True)
def test_phase25_outbox_backlog(journey):
    import json
    import time
    from backend.models import Task, TaskOutbox
    from backend.services.task_outbox import dispatch_pending, outbox_health
    from backend.services.worker_leases import claim, fenced_update
    _, factory, _, engine = journey
    keys = [str(uuid4()) for _ in range(100)]
    with factory() as db:
        db.add_all([Task(id=k, type='paper.generate', status='pending') for k in keys])
        db.flush()
        db.add_all([TaskOutbox(task_id=k, args=[]) for k in keys]); db.commit()
        assert outbox_health(db)['unpublished'] == 100
        def offline(*args):
            raise ConnectionError('simulated broker outage')
        assert dispatch_pending(db, limit=20, publisher=offline) == 0
        assert outbox_health(db)['unpublished'] == 100
        published = []
        start = time.perf_counter()
        for _ in range(5):
            assert dispatch_pending(db, limit=20, publisher=lambda k, args: published.append(k)) == 20
        seconds = time.perf_counter() - start
        assert len(set(published)) == 100 and set(published) == set(keys)
        assert dispatch_pending(db, publisher=lambda *args: pytest.fail('duplicate dispatch')) == 0
        for k in published:
            token = claim(db, k)
            assert token and not claim(db, k)
            assert fenced_update(db, k, token, status='completed', lease_token=None, lease_until=None)
        assert outbox_health(db)['pending'] == 0
    assert engine.pool.checkedout() == 0
    print('PHASE25_OUTBOX ' + json.dumps({'jobs': 100, 'dispatch_seconds': round(seconds, 3), 'dispatch_per_second': round(100/seconds, 2), 'pending_after': 0, 'publisher': 'synthetic'}))
