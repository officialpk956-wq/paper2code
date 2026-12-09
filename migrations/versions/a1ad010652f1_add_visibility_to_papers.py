"""Add visibility to papers

Revision ID: a1ad010652f1
Revises: i1j2k3l4m5n6
Create Date: 2026-06-28 23:49:25.559968

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1ad010652f1'
down_revision: Union[str, Sequence[str], None] = 'i1j2k3l4m5n6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Earlier revisions already added the other columns and indexes.
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.add_column(sa.Column('hashed_password', sa.String(255), nullable=True))
        batch_op.add_column(sa.Column('email_drip_opt_out', sa.Boolean(), server_default='false', nullable=False))
        batch_op.add_column(sa.Column('email_digest', sa.Boolean(), server_default='false', nullable=False))
        batch_op.create_index('ix_user_points_desc', ['points'], unique=False)


def downgrade() -> None:
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.drop_index('ix_user_points_desc')
        batch_op.drop_column('email_digest')
        batch_op.drop_column('email_drip_opt_out')
        batch_op.drop_column('hashed_password')
