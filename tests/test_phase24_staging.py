"""Offline tests of staging promotion gates; no live provider requests."""
from unittest.mock import Mock

import pytest

from scripts import test_phase22_live as smoke

SHA = 'a' * 40


@pytest.fixture
def staging_env(monkeypatch):
    monkeypatch.setenv('P2C_STAGING_URL', 'https://staging.example.invalid')
    monkeypatch.setenv('P2C_STAGING_TOKEN', 'synthetic-not-real')
    monkeypatch.setenv('P2C_RELEASE_SHA', SHA)
    monkeypatch.setattr(smoke, 'synthetic_pdf', lambda: b'%PDF-1.4 synthetic')


def test_phase24_staging_rejects_wrong_release(staging_env, monkeypatch):
    import requests
    response = Mock(status_code=200)
    response.json.return_value = {'channel': 'production', 'revision': SHA}
    request = Mock(return_value=response)
    monkeypatch.setattr(requests, 'request', request)
    clock = iter([0, 601])
    monkeypatch.setattr(smoke.time, 'monotonic', lambda: next(clock))
    with pytest.raises(TimeoutError):
        smoke.staging()
    assert request.call_count == 1
    assert 'headers' not in request.call_args.kwargs


def test_phase24_staging_verified_paper(staging_env, monkeypatch):
    import requests
    data = {
        '/api/health/release': {'channel': 'staging', 'revision': SHA},
        '/api/health/ready': {'ready': True},
        '/api/health/celery': {'ready': True},
        '/api/auth/me': {'id': 42},
        '/api/tutor/messages': {'session_id': 'test', 'answer': 'Two'},
        '/api/papers/upload': {'task_id': 'task-1'},
        '/api/tasks/task-1': {'status': 'completed', 'result': {'paper_id': 1, 'generation_status': 'success', 'code_source': 'llm'}},
        '/api/papers/1': {'metadata': {'visibility': 'private'}, 'verification_report': {'passed': True}},
    }
    def request(method, url, **kwargs):
        response = Mock(status_code=200)
        response.json.return_value = data[url.removeprefix('https://staging.example.invalid')]
        return response
    monkeypatch.setattr(requests, 'request', request)
    assert smoke.staging()['revision'] == SHA
    data['/api/tasks/task-1']['result']['generation_status'] = 'needs_review'
    with pytest.raises(AssertionError, match='Paper generation not verified'):
        smoke.staging()


def test_phase24_release_identity(monkeypatch):
    from backend.routers.health import health_release
    from fastapi import HTTPException
    monkeypatch.setenv('P2C_RELEASE_CHANNEL', 'staging')
    monkeypatch.setenv('P2C_RELEASE_SHA', SHA)
    assert health_release().status_code == 200
    monkeypatch.setenv('P2C_RELEASE_SHA', 'bad')
    with pytest.raises(HTTPException) as exc:
        health_release()
    assert exc.value.status_code == 503
