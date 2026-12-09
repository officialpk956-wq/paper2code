"""Create previously unmanaged authentication tables without replacing existing data."""

import sqlalchemy as sa
from alembic import op

revision = "t1u2v3w4x5y6"
down_revision = "s0t1u2v3w4x5"
branch_labels = None
depends_on = None


def upgrade():
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("user_sessions"):
        op.create_table(
            "user_sessions",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "user_id",
                sa.Integer(),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("refresh_token_hash", sa.String(255), nullable=False),
            sa.Column("ip_address", sa.String(45)),
            sa.Column("user_agent", sa.String(512)),
            sa.Column("browser", sa.String(100)),
            sa.Column("os", sa.String(100)),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("last_used_at", sa.DateTime(), nullable=False),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("revoked", sa.Boolean(), nullable=False),
            sa.Column("rotated_at", sa.DateTime()),
        )
        for col in ("user_id", "refresh_token_hash"):
            op.create_index(f"ix_user_sessions_{col}", "user_sessions", [col])
    for table in ("verification_tokens", "reset_tokens"):
        if not inspector.has_table(table):
            op.create_table(
                table,
                sa.Column("id", sa.Integer(), primary_key=True),
                sa.Column(
                    "user_id",
                    sa.Integer(),
                    sa.ForeignKey("users.id", ondelete="CASCADE"),
                    nullable=False,
                ),
                sa.Column("token_hash", sa.String(255), nullable=False),
                sa.Column("expires_at", sa.DateTime(), nullable=False),
                sa.Column("used", sa.Boolean(), nullable=False),
            )
            for col in ("user_id", "token_hash"):
                op.create_index(f"ix_{table}_{col}", table, [col])
    if not inspector.has_table("audit_logs"):
        op.create_table(
            "audit_logs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL")),
            sa.Column("action", sa.String(100), nullable=False),
            sa.Column("ip_address", sa.String(45)),
            sa.Column("device", sa.String(255)),
            sa.Column("timestamp", sa.DateTime(), nullable=False),
            sa.Column("metadata_json", sa.JSON()),
        )
        op.create_index("ix_audit_logs_user_id", "audit_logs", ["user_id"])


def downgrade():
    # Tables may predate this migration; never delete authentication records.
    raise RuntimeError(
        "Authentication table migration is forward-only; use reviewed backup recovery"
    )
