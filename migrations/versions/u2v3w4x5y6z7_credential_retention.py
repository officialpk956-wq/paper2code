"""Index credential expiry for bounded retention scans."""
from alembic import op

revision = "u2v3w4x5y6z7"
down_revision = "t1u2v3w4x5y6"
branch_labels = None
depends_on = None

TABLES = ("user_sessions", "verification_tokens", "reset_tokens",
          "email_verification_tokens", "password_reset_tokens")


def upgrade():
    for table in TABLES:
        op.create_index(f"ix_{table}_retention", table, ["expires_at", "id"])


def downgrade():
    for table in reversed(TABLES):
        op.drop_index(f"ix_{table}_retention", table_name=table)
