"""AI reservation lifecycle and provider outcome history."""

import sqlalchemy as sa
from alembic import op

revision = "r9s0t1u2v3w4"
down_revision = "q8r9s0t1u2v3"
branch_labels = None
depends_on = None


def upgrade():
    for name, kind in (
        ("requested_model", sa.String(100)),
        ("outcome", sa.String(20)),
        ("finished_at", sa.DateTime(timezone=True)),
        ("lease_until", sa.DateTime(timezone=True)),
    ):
        op.add_column("usage_log", sa.Column(name, kind, nullable=True))
    op.create_index("ix_usage_provider_finished", "usage_log", ["requested_model", "finished_at"])
    op.create_index("ix_usage_user_lease", "usage_log", ["user_id", "lease_until"])


def downgrade():
    op.drop_index("ix_usage_user_lease", table_name="usage_log")
    op.drop_index("ix_usage_provider_finished", table_name="usage_log")
    for name in ("lease_until", "finished_at", "outcome", "requested_model"):
        op.drop_column("usage_log", name)
