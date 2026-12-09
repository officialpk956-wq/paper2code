"""Unique durable upload confirmation identity."""
from alembic import op
import sqlalchemy as sa

revision = "p7q8r9s0t1u2"
down_revision = "o6p7q8r9s0t1"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("tasks") as batch:
        batch.add_column(sa.Column("request_key", sa.String(64), nullable=True))
        batch.create_unique_constraint("uq_tasks_request_key", ["request_key"])


def downgrade():
    with op.batch_alter_table("tasks") as batch:
        batch.drop_constraint("uq_tasks_request_key", type_="unique")
        batch.drop_column("request_key")
