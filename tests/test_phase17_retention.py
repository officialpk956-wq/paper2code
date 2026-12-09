from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Column, DateTime, Integer, MetaData, Table, create_engine, select
from sqlalchemy.orm import Session

from backend.services.credential_retention import CREDENTIAL_TABLES, prune_expired_credentials

NOW = datetime(2026, 12, 8, tzinfo=UTC)


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    metadata = MetaData()
    for name in CREDENTIAL_TABLES:
        Table(name, metadata, Column("id", Integer, primary_key=True),
              Column("expires_at", DateTime, nullable=False))
    metadata.create_all(engine)
    with Session(engine) as session:
        for table in metadata.tables.values():
            session.execute(table.insert(), [
                {"id": i, "expires_at": NOW.replace(tzinfo=None) - timedelta(days=days)}
                for i, days in enumerate((40, 31, 30, 1, -1), 1)
            ])
        session.commit()
        yield session, metadata
    engine.dispose()


def test_preview_does_not_delete(db):
    session, metadata = db
    result = prune_expired_credentials(session, now=NOW)
    assert result["dry_run"] and set(result["counts"].values()) == {2}
    for table in metadata.tables.values():
        assert len(session.scalars(select(table.c.id)).all()) == 5


def test_bounded_and_idempotent(db):
    session, metadata = db
    for expected in (1, 1, 0):
        result = prune_expired_credentials(session, dry_run=False, batch_size=1, now=NOW)
        assert set(result["counts"].values()) == {expected}
    for table in metadata.tables.values():
        assert session.scalars(select(table.c.id).order_by(table.c.id)).all() == [3, 4, 5]


@pytest.mark.parametrize("size", [0, -1, 5001, True, 2.5])
def test_invalid_batch_size(db, size):
    with pytest.raises(ValueError):
        prune_expired_credentials(db[0], batch_size=size)


def test_rollback_if_table_missing(db):
    session, metadata = db
    metadata.tables[CREDENTIAL_TABLES[-1]].drop(session.connection())
    session.commit()
    with pytest.raises(Exception):
        prune_expired_credentials(session, dry_run=False, now=NOW)
    assert len(session.scalars(select(metadata.tables[CREDENTIAL_TABLES[0]].c.id)).all()) == 5


def test_retention_migration_indexes(db):
    import importlib
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from sqlalchemy import inspect

    session, _ = db
    connection = session.connection()
    migration = importlib.import_module("migrations.versions.u2v3w4x5y6z7_credential_retention")
    with Operations.context(MigrationContext.configure(connection)):
        migration.upgrade()
        for name in CREDENTIAL_TABLES:
            assert any(index["column_names"] == ["expires_at", "id"]
                       for index in inspect(connection).get_indexes(name))
        migration.downgrade()
        for name in CREDENTIAL_TABLES:
            assert not inspect(connection).get_indexes(name)
