import asyncio
from types import SimpleNamespace

import pytest

from core.llm_transport import capture_llm_trace, complete, complete_async


def response():
    return SimpleNamespace(
        model="fake/model", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    )


def test_transport_limits_and_redacts():
    observed = []

    def provider(**kwargs):
        assert kwargs["timeout"] > 0
        assert kwargs["max_tokens"] > 0
        assert kwargs["num_retries"] == 0
        return response()

    with capture_llm_trace(observer=observed.append) as trace:
        complete(
            provider=provider, model="fake", messages=[{"role": "user", "content": "private paper"}]
        )
        assert trace == observed
        assert trace[0]["served_model"] == "fake/model"
        assert trace[0]["prompt_tokens"] == 10
        assert len(trace[0]["prompt_sha256"]) == 64
        assert "private paper" not in repr(trace)


def test_job_cap_stops_provider(monkeypatch):
    monkeypatch.setenv("LLM_MAX_CALLS_PER_JOB", "1")
    with capture_llm_trace():
        complete(provider=lambda **kwargs: response(), model="fake")
        with pytest.raises(RuntimeError, match="call budget"):
            complete(provider=lambda **kwargs: pytest.fail("provider called"), model="fake")


def test_failure_and_context_isolation():
    def fail(**kwargs):
        raise ConnectionError("secret credentials")

    with capture_llm_trace() as trace:
        with pytest.raises(ConnectionError, match="secret credentials"):
            complete(provider=fail, model="fake")
        assert trace[0]["error_type"] == "ConnectionError"
        assert "secret credentials" not in repr(trace)
    with capture_llm_trace() as new:
        assert not new


def test_async_transport():
    async def provider(**kwargs):
        assert kwargs["num_retries"] == 0
        return response()

    async def run():
        with capture_llm_trace() as trace:
            await complete_async(provider=provider, model="fake")
            assert trace[0]["completion_tokens"] == 5

    asyncio.run(run())


def test_preflight_blocks_call():
    def deny():
        raise RuntimeError("quota exhausted")

    with capture_llm_trace(preflight=deny):
        with pytest.raises(RuntimeError, match="quota"):
            complete(provider=lambda **kwargs: pytest.fail("provider called"), model="fake")
