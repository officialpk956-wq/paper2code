"""Live PostgreSQL checks using only a disposable local acceptance database."""
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import Column, DateTime, Integer, MetaData, Table, create_engine, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.services.credential_retention import CREDENTIAL_TABLES, prune_expired_credentials


def postgres_url():
    dsn = os.getenv("P2C_CI_POSTGRES_URL")
    if not dsn:
        pytest.skip("Disposable PostgreSQL not configured")
    url = make_url(dsn)
    assert url.host == "127.0.0.1" and url.database == "p2c_ci"
    return url


def test_postgres_retention_skip_locked():
    url = postgres_url()
    schema = "p2c_retention_test_" + uuid4().hex
    base = create_engine(url)
    with base.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    metadata = MetaData()
    now = datetime.now(UTC)
    try:
        for name in CREDENTIAL_TABLES:
            Table(name, metadata, Column("id", Integer, primary_key=True),
                  Column("expires_at", DateTime(timezone=True), nullable=False))
        metadata.create_all(engine)
        with engine.begin() as connection:
            for table in metadata.tables.values():
                connection.execute(table.insert(), [
                    {"id": 1, "expires_at": now - timedelta(days=60)},
                    {"id": 2, "expires_at": now - timedelta(days=45)},
                    {"id": 3, "expires_at": now + timedelta(days=1)},
                ])
        first = metadata.tables[CREDENTIAL_TABLES[0]]
        with Session(engine) as locker, Session(engine) as worker:
            locker.execute(select(first).where(first.c.id == 1).with_for_update()).one()
            result = prune_expired_credentials(worker, dry_run=False, batch_size=1, now=now)
            assert set(result["counts"].values()) == {1}
            assert worker.scalars(select(first.c.id).order_by(first.c.id)).all() == [1, 3]
            locker.rollback()
            result = prune_expired_credentials(worker, dry_run=False, batch_size=1, now=now)
            assert set(result["counts"].values()) == {1}
            for table in metadata.tables.values():
                assert worker.scalars(select(table.c.id)).all() == [3]
            assert set(prune_expired_credentials(worker, now=now)["counts"].values()) == {0}
    finally:
        engine.dispose()
        with base.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        base.dispose()


def test_postgres_history_index_plan():
    engine = create_engine(postgres_url())
    try:
        with engine.connect() as connection:
            indexes = {item["name"] for item in inspect(connection).get_indexes("dojo_submissions")}
            assert {"ix_submission_user_history", "ix_submission_problem_history"} <= indexes
            # Tiny test tables favor sequential scans; confirm index eligibility, not production costs.
            connection.execute(text("SET LOCAL enable_seqscan = off"))
            connection.execute(text("SET LOCAL enable_sort = off"))
            for predicate, index in [
                ("user_id = 1", "ix_submission_user_history"),
                ("user_id = 1 AND problem_id = 'p'", "ix_submission_problem_history"),
            ]:
                plan = connection.execute(text(f"EXPLAIN SELECT id FROM dojo_submissions WHERE {predicate} ORDER BY created_at DESC, id DESC LIMIT 20")).scalars().all()
                assert any(index in line for line in plan), plan
    finally:
        engine.dispose()


def test_real_redis_stats_cache(monkeypatch):
    from redis import Redis
    from backend.services import dojo_stats_cache

    url = os.getenv("P2C_CI_REDIS_URL")
    if not url:
        pytest.skip("Disposable Redis not configured")
    cache = Redis.from_url(url)
    key = "p2c:test:stats:" + uuid4().hex
    monkeypatch.setattr(dojo_stats_cache, "KEY", key)
    value = dict(total_users=1, total_submissions=2, total_problems=3, avg_acceptance_rate=0.5)
    calls = []

    def load():
        calls.append(1)
        return value

    try:
        assert dojo_stats_cache.public_stats(cache, load) == value
        assert 0 < cache.ttl(key) <= dojo_stats_cache.TTL
        assert dojo_stats_cache.public_stats(cache, load) == value
        assert len(calls) == 1
        cache.setex(key, 60, "invalid-json")
        assert dojo_stats_cache.public_stats(cache, load) == value
        assert len(calls) == 2
    finally:
        cache.delete(key)
        cache.close()
