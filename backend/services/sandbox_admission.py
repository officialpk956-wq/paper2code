"""Shared Dojo admission, with expiring ownership tokens and fail-closed Redis errors."""

import os
from contextlib import asynccontextmanager, contextmanager
from threading import BoundedSemaphore
from uuid import uuid4

import anyio
from redis.exceptions import RedisError


class SandboxBusy(RuntimeError):
    pass


# Redis supplies the clock so different replica clocks cannot expire each other's leases.
ACQUIRE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[2]), ARGV[3])
redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[2]))
return 1
"""
KEY = "p2c:dojo:admission:v1"


class SandboxAdmission:
    def __init__(self, limit: int, *, client=None, distributed=False, lease_ms=900000):
        if limit < 1 or lease_ms < 1:
            raise ValueError("Sandbox concurrency and lease must be positive")
        self._slots = BoundedSemaphore(limit)
        self.limit = limit
        self.client = client
        self.distributed = distributed
        self.lease_ms = lease_ms

    @contextmanager
    def slot(self):
        if not self._slots.acquire(blocking=False):
            raise SandboxBusy("Sandbox capacity reached; retry shortly")
        token = uuid4().hex
        acquired = False
        try:
            if self.distributed:
                try:
                    if self.client is None or not self.client.eval(
                        ACQUIRE, 1, KEY, self.limit, self.lease_ms, token
                    ):
                        raise SandboxBusy("Shared sandbox capacity unavailable; retry shortly")
                    acquired = True
                except RedisError as exc:
                    raise SandboxBusy("Shared sandbox capacity unavailable; retry shortly") from exc
            yield
        finally:
            try:
                if acquired:
                    try:
                        self.client.zrem(KEY, token)
                    except RedisError:
                        # Ownership expires automatically after a failed release or worker death.
                        pass
            finally:
                self._slots.release()

    @asynccontextmanager
    async def async_slot(self):
        manager = self.slot()
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(manager.__enter__)
        try:
            yield
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(manager.__exit__, None, None, None)


def build_admission():
    distributed = (
        os.getenv(
            "DOJO_DISTRIBUTED_ADMISSION",
            "true" if os.getenv("ENVIRONMENT", "development").lower() == "production" else "false",
        ).lower()
        == "true"
    )
    limit = int(
        os.getenv("DOJO_GLOBAL_CONCURRENCY" if distributed else "DOJO_SYNC_CONCURRENCY", "8")
    )
    client = None
    if distributed:
        import redis

        from backend.config import RedisSettings
        from backend.modules.security.redis_tls import secure_redis_url

        client = redis.from_url(
            secure_redis_url(RedisSettings.from_env().broker),
            socket_connect_timeout=2,
            socket_timeout=2,
        )
    return SandboxAdmission(limit, client=client, distributed=distributed)


admission = build_admission()
