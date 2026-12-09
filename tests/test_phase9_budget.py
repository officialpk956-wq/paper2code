from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import Base, UsageLog, User
from backend.services.llm_usage import estimate_prompt, reserve_usage, settle_usage
from core.llm_client import BudgetExceededError
from core.llm_transport import capture_llm_trace, complete

OPTIONS = {"model": "fake", "messages": [{"role": "user", "content": "test"}], "max_tokens": 100}


def test_concurrent_reservations(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'budget.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(User(id=1, email="test@example.invalid", name="Test"))
        db.commit()
    budget = (estimate_prompt(OPTIONS) + 100) * 3

    def attempt(_):
        with Session(engine) as db:
            try:
                reserve_usage(db, 1, "test", OPTIONS, budget=budget)
                return True
            except BudgetExceededError:
                return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(20))) == 3
    with Session(engine) as db:
        assert db.query(UsageLog).count() == 3
    engine.dispose()


def test_transport_settlement_and_unknown_usage():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(User(id=1, email="test@example.invalid", name="Test"))
        db.commit()

        def reserve(options):
            return reserve_usage(db, 1, "test", options, budget=10000)

        def settle(reservation, record):
            settle_usage(db, reservation, record)

        def fail(**kwargs):
            raise ConnectionError("unknown provider outcome")

        with capture_llm_trace(reserve=reserve, settle=settle):
            complete(
                provider=lambda **kwargs: SimpleNamespace(
                    model="fake", usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7)
                ),
                **OPTIONS,
            )
            with pytest.raises(ConnectionError):
                complete(provider=fail, **OPTIONS)
        rows = db.query(UsageLog).order_by(UsageLog.id).all()
        assert (rows[0].prompt_tokens, rows[0].completion_tokens) == (5, 7)
        assert (rows[1].prompt_tokens, rows[1].completion_tokens) == (estimate_prompt(OPTIONS), 100)
    engine.dispose()


def test_lifecycle_and_fallback():
    from datetime import UTC, datetime, timedelta

    from core.llm_transport import ProviderUnavailableError

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(User(id=1, email="test@example.invalid", name="Test"))
        db.commit()

        def reserve(options):
            return reserve_usage(db, 1, "test", options, budget=100000, max_inflight=1)

        def settle(reservation, record):
            settle_usage(db, reservation, record)

        first = reserve(OPTIONS)
        with pytest.raises(BudgetExceededError):
            reserve(OPTIONS)
        failure = {
            "prompt_tokens": None,
            "completion_tokens": None,
            "error_type": "ConnectionError",
        }
        settle(first, failure)
        for _ in range(2):
            settle(reserve(OPTIONS), failure)
        with pytest.raises(ProviderUnavailableError):
            reserve(OPTIONS)
        with capture_llm_trace(reserve=reserve, settle=settle):
            result = complete(
                provider=lambda **kw: SimpleNamespace(
                    model=kw["model"], usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3)
                ),
                fallbacks=["backup"],
                **OPTIONS,
            )
        assert result.model == "backup"
        assert db.query(UsageLog).filter_by(outcome="provider_failure").count() == 3
        assert db.query(UsageLog).filter_by(outcome="success").count() == 1
        assert reserve_usage(
            db, 1, "test", OPTIONS, budget=100000, now=datetime.now(UTC) + timedelta(seconds=61)
        )
    engine.dispose()


def test_stream_settles_after_consumption():
    import asyncio
    from contextlib import aclosing

    from core.llm_transport import complete_async

    async def run():
        records = []

        async def provider(**kw):
            async def stream():
                yield SimpleNamespace(usage=None)
                yield SimpleNamespace(
                    model="fake", usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7)
                )

            return stream()

        with capture_llm_trace(
            reserve=lambda opts: 1, settle=lambda rid, record: records.append(record)
        ):
            stream = await complete_async(provider=provider, stream=True, **OPTIONS)
            assert records == []
            async for _ in stream:
                pass
            assert records[0]["completion_tokens"] == 7
            stream = await complete_async(provider=provider, stream=True, **OPTIONS)
            async with aclosing(stream):
                async for _ in stream:
                    break
            assert records[1]["error_type"] == "GeneratorExit"

    asyncio.run(run())
