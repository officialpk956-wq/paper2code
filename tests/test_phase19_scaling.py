import asyncio
from threading import Lock

import pytest
from redis.exceptions import ConnectionError

from backend.services.sandbox_admission import ACQUIRE, KEY, SandboxAdmission, SandboxBusy


class FakeRedis:
    def __init__(self):
        self.entries = {}
        self.now = 0
        self.lock = Lock()
        self.broken = False

    def eval(self, script, keys, key, limit, ttl, token):
        assert script == ACQUIRE and keys == 1 and key == KEY
        if self.broken:
            raise ConnectionError("offline")
        with self.lock:
            self.entries = {k: v for k, v in self.entries.items() if v > self.now}
            if len(self.entries) >= limit:
                return 0
            self.entries[token] = self.now + ttl
            return 1

    def zrem(self, key, token):
        if self.broken:
            raise ConnectionError("offline")
        with self.lock:
            self.entries.pop(token, None)


def test_shared_capacity_and_release():
    client = FakeRedis()
    a = SandboxAdmission(2, client=client, distributed=True)
    b = SandboxAdmission(2, client=client, distributed=True)
    with a.slot(), b.slot():
        with pytest.raises(SandboxBusy):
            with b.slot():
                pass
    assert not client.entries
    with b.slot(), a.slot():
        pass


def test_expiry_and_stale_release():
    client = FakeRedis()
    a = SandboxAdmission(1, client=client, distributed=True, lease_ms=10)
    b = SandboxAdmission(1, client=client, distributed=True, lease_ms=10)
    with a.slot():
        client.now = 11
        with b.slot():
            assert len(client.entries) == 1
            client.broken = True
        client.broken = False
    assert len(client.entries) == 1
    client.now = 22
    with a.slot():
        assert len(client.entries) == 1


def test_failure_closed_and_recovery():
    client = FakeRedis()
    admission = SandboxAdmission(1, client=client, distributed=True)
    client.broken = True
    with pytest.raises(SandboxBusy):
        with admission.slot():
            pytest.fail("admitted")
    client.broken = False
    with admission.slot():
        pass
    assert not client.entries


def test_exception_release():
    client = FakeRedis()
    admission = SandboxAdmission(1, client=client, distributed=True)
    with pytest.raises(ValueError):
        with admission.slot():
            raise ValueError("provider")
    assert not client.entries


def test_async_slot():
    client = FakeRedis()
    admission = SandboxAdmission(1, client=client, distributed=True)
    async def run():
        async with admission.async_slot():
            assert len(client.entries) == 1
        assert not client.entries
    asyncio.run(run())


def test_local_mode():
    admission = SandboxAdmission(1)
    with admission.slot():
        with pytest.raises(SandboxBusy):
            with admission.slot():
                pass
    with admission.slot():
        pass


def test_real_redis_when_configured(monkeypatch):
    import os
    from uuid import uuid4
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import redis
    from backend.services import sandbox_admission as module

    url = os.getenv("P2C_CI_REDIS_URL")
    if not url:
        pytest.skip("Disposable Redis not configured")
    assert url in ("redis://127.0.0.1:6379/15", "redis://127.0.0.1:6387/15")
    key = "p2c:phase19:test:" + uuid4().hex
    monkeypatch.setattr(module, "KEY", key)
    client = redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)
    barrier = Barrier(8, timeout=10)
    release = Barrier(8, timeout=10)

    def attempt(_):
        admission = SandboxAdmission(3, client=client, distributed=True)
        barrier.wait()
        try:
            with admission.slot():
                release.wait()
                return True
        except SandboxBusy:
            release.wait()
            return False

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            assert sum(pool.map(attempt, range(8))) == 3
        assert client.zcard(key) == 0
    finally:
        client.delete(key)
        client.close()
