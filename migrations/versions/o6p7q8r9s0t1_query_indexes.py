"""Indexes for task recovery and outbox scans."""
from alembic import op

revision = "o6p7q8r9s0t1"
down_revision = "n5o6p7q8r9s0"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index("ix_task_status_updated", "tasks", ["status", "updated_at"])
    op.create_index("ix_outbox_pending_created", "task_outbox", ["published_at", "created_at"])


def downgrade():
    op.drop_index("ix_outbox_pending_created", table_name="task_outbox")
    op.drop_index("ix_task_status_updated", table_name="tasks")
