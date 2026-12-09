import json

import pytest
from redis.exceptions import ConnectionError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from backend.models import Base, DojoSubmission, Problem, User
from backend.repositories.dojo_stats_repository import global_stats, user_stats
from backend.services.dojo_stats_cache import KEY, TTL, public_stats


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([User(id=1, name="A", email="a@example.invalid", points=10),
                         User(id=2, name="B", email="b@example.invalid", points=20)])
        session.add_all([Problem(id="a", difficulty="Easy", acceptance_rate=.5),
                         Problem(id="b", difficulty="Hard", acceptance_rate=1, is_retired=True)])
        session.flush()
        session.add_all([DojoSubmission(user_id=1, problem_id="a", code="x", passed=True, is_best=True),
                         DojoSubmission(user_id=1, problem_id="a", code="y", passed=False),
                         DojoSubmission(user_id=2, problem_id="b", code="z", passed=True, is_best=True)])
        session.commit()
        yield session, engine
    engine.dispose()


def test_query_budget_and_isolation(db):
    session, engine = db
    statements = []
    event.listen(engine, "before_cursor_execute", lambda *args: statements.append(args[2]))
    assert global_stats(session) == {"total_users": 2, "total_submissions": 3,
                                     "total_problems": 1, "avg_acceptance_rate": .5}
    assert len(statements) == 1
    statements.clear()
    assert user_stats(session, 1, 10) == {"total_solved": 1, "solved_by_difficulty": {"Easy": 1},
                                         "total_submissions": 2, "problems_attempted": 1, "leaderboard_rank": 2}
    assert len(statements) == 3
    assert all("dojo_submissions.code" not in sql for sql in statements)
    assert user_stats(session, 99, 0)["total_solved"] == 0


VALUE = {"total_users": 2, "total_submissions": 3, "total_problems": 1, "avg_acceptance_rate": .5}


class Cache:
    def __init__(self, raw=None, broken=False):
        self.raw, self.broken, self.written = raw, broken, None

    def get(self, key):
        assert key == KEY
        if self.broken:
            raise ConnectionError("offline")
        return self.raw

    def setex(self, key, ttl, value):
        if self.broken:
            raise ConnectionError("offline")
        self.written = key, ttl, json.loads(value)


def test_cache_hit():
    assert public_stats(Cache(json.dumps(VALUE)), lambda: pytest.fail("unexpected query")) == VALUE


@pytest.mark.parametrize("raw", [None, "bad-json", "[]", '{"total_users": -1}', "x" * 2049, json.dumps({**VALUE, "avg_acceptance_rate": float("nan")})])
def test_cache_miss_and_invalid(raw):
    cache = Cache(raw)
    assert public_stats(cache, lambda: VALUE) == VALUE
    assert cache.written == (KEY, TTL, VALUE)


def test_cache_unavailable():
    assert public_stats(Cache(broken=True), lambda: VALUE) == VALUE
    assert public_stats(None, lambda: VALUE) == VALUE



def test_history_index_migration(db):
    import importlib
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from sqlalchemy import inspect, text

    session, _ = db
    connection = session.connection()
    migration = importlib.import_module("migrations.versions.v3w4x5y6z7a8_dojo_history_indexes")
    with Operations.context(MigrationContext.configure(connection)):
        migration.downgrade()
        migration.upgrade()
        names = {index["name"] for index in inspect(connection).get_indexes("dojo_submissions")}
        assert {"ix_submission_user_history", "ix_submission_problem_history"} <= names
        plan = connection.execute(text("EXPLAIN QUERY PLAN SELECT id FROM dojo_submissions "
                                       "WHERE user_id=1 ORDER BY created_at DESC, id DESC LIMIT 20")).all()
        assert any("ix_submission_user_history" in str(row) for row in plan)
        migration.downgrade()
        assert not {"ix_submission_user_history", "ix_submission_problem_history"} & {
            index["name"] for index in inspect(connection).get_indexes("dojo_submissions")}
