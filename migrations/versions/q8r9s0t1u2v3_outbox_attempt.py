"""Track outbox attempts so failed messages do not starve newer work."""
from alembic import op
import sqlalchemy as sa

revision = "q8r9s0t1u2v3"
down_revision = "p7q8r9s0t1u2"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("task_outbox", sa.Column("last_attempt_at", sa.DateTime(), nullable=True))


def downgrade():
    op.drop_column("task_outbox", "last_attempt_at")
