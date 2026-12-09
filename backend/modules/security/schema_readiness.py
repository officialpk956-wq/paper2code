"""Read-only production schema gate; never stamp or mutate a database."""

from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import inspect


def validate_schema_readiness(engine):
    root = Path(__file__).resolve().parents[3]
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "migrations"))
    expected = set(ScriptDirectory.from_config(config).get_heads())
    with engine.connect() as connection:
        actual = set(MigrationContext.configure(connection).get_current_heads())
        if actual != expected:
            raise RuntimeError(
                "Database migration required: run the reviewed Alembic release migration."
            )
        from backend.models import Base
        from backend.modules.auth import models as auth_models  # noqa: F401

        inspector = inspect(connection)
        tables = set(inspector.get_table_names())
        for table in Base.metadata.sorted_tables:
            if table.name not in tables:
                raise RuntimeError(f"Database schema missing table: {table.name}")
            columns = {column["name"] for column in inspector.get_columns(table.name)}
            if set(table.columns.keys()) - columns:
                raise RuntimeError(f"Database schema missing columns: {table.name}")
