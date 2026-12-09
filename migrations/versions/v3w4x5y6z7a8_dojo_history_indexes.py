"""Composite indexes for stable Dojo submission history pagination."""
from alembic import op

revision = "v3w4x5y6z7a8"
down_revision = "u2v3w4x5y6z7"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index("ix_submission_user_history", "dojo_submissions", ["user_id", "created_at", "id"])
    op.create_index("ix_submission_problem_history", "dojo_submissions", ["user_id", "problem_id", "created_at", "id"])


def downgrade():
    op.drop_index("ix_submission_problem_history", table_name="dojo_submissions")
    op.drop_index("ix_submission_user_history", table_name="dojo_submissions")
