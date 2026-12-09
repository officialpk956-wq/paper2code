"""Typed, side-effect-free infrastructure configuration.

Environment loading is owned by application entrypoints. Readers may inject a
mapping for isolated tests without changing process-global state.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field


def _integer(env, name, default, minimum=0):
    value = int(env.get(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class DatabaseSettings:
    url: str = field(repr=False)
    pool_size: int = 20
    max_overflow: int = 30
    pool_timeout: int = 10
    echo: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        return cls(
            env.get("DATABASE_URL", "sqlite:///./tensortonic_dev.db"),
            _integer(env, "DB_POOL_SIZE", 20, 1),
            _integer(env, "DB_MAX_OVERFLOW", 30),
            _integer(env, "DB_POOL_TIMEOUT", 10, 1),
            env.get("SQLALCHEMY_ECHO", "false").lower() == "true",
        )


@dataclass(frozen=True)
class RedisSettings:
    broker: str = field(repr=False)
    result_backend: str = field(repr=False)
    cache: str = field(repr=False)
    sessions: str = field(repr=False)
    rate_limit: str = field(repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        base = env.get("REDIS_URL", "redis://localhost:6379/0")
        # An explicitly configured managed Redis is shared unless overridden.
        return cls(
            env.get("CELERY_BROKER_URL", base),
            env.get("CELERY_RESULT_BACKEND", base),
            env.get("REDIS_CACHE_URL", env.get("REDIS_URL", "redis://localhost:6379/0")),
            env.get("REDIS_SESSIONS_URL", env.get("REDIS_URL", "redis://localhost:6379/1")),
            env.get("REDIS_RATE_LIMIT_URL", env.get("REDIS_URL", "redis://localhost:6379/2")),
        )


@dataclass(frozen=True)
class PaperSettings:
    monthly_limit: int = 0
    storage_limit_bytes: int = 500 * 1024 * 1024

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        return cls(
            _integer(env, "PAPER_MONTHLY_LIMIT", 0),
            _integer(env, "STORAGE_QUOTA_MB", 500) * 1024 * 1024,
        )
