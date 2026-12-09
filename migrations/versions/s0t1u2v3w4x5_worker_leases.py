"""Fenced paper worker leases."""

import sqlalchemy as sa
from alembic import op

revision = "s0t1u2v3w4x5"
down_revision = "r9s0t1u2v3w4"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("tasks", sa.Column("lease_token", sa.String(36), nullable=True))
    op.add_column("tasks", sa.Column("lease_until", sa.DateTime(), nullable=True))
    op.add_column(
        "tasks", sa.Column("recovery_count", sa.Integer(), server_default="0", nullable=False)
    )
    op.create_index("ix_task_lease_expiry", "tasks", ["status", "lease_until"])


def downgrade():
    op.drop_index("ix_task_lease_expiry", table_name="tasks")
    for name in ("recovery_count", "lease_until", "lease_token"):
        op.drop_column("tasks", name)
