from unittest.mock import Mock
import pytest
from scripts.verify_release_health import verify

SHA = "a" * 40


def run(channel="production", sha=SHA, ready=True, worker=True, expected=SHA):
    now = [0]
    def sleep(seconds):
        now[0] += seconds
    def get(url, **kwargs):
        assert kwargs["allow_redirects"] is False
        data = {"/api/health/release": {"channel": channel, "revision": sha},
                "/api/health/ready": {"ready": ready},
                "/api/health/celery": {"ready": worker}}
        return Mock(status_code=200, json=lambda: data[url.removeprefix("https://example.invalid")])
    return verify("https://example.invalid", "production", expected, 20,
                  get=get, clock=lambda: now[0], sleep=sleep)


def test_phase28_healthy_release():
    assert run()["samples"] == 3


@pytest.mark.parametrize("overrides", [{"channel": "staging"}, {"sha": "b" * 40},
                                      {"ready": False}, {"worker": False}])
def test_phase28_unhealthy_release(overrides):
    with pytest.raises(TimeoutError):
        run(**overrides)


def test_phase28_discover():
    assert run(expected=None)["revision"] == SHA


@pytest.mark.parametrize("origin", ["http://example.invalid", "https://u:p@example.invalid", "https://example.invalid/path"])
def test_phase28_invalid_origin(origin):
    with pytest.raises(ValueError):
        verify(origin, "production", SHA)
