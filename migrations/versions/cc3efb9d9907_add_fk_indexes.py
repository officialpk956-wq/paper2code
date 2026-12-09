"""add_fk_indexes

Revision ID: cc3efb9d9907
Revises: b073274a0070
Create Date: 2026-06-25 02:09:16.628515

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'cc3efb9d9907'
down_revision: Union[str, Sequence[str], None] = 'b073274a0070'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # Historical schema definitions omitted by the original migration.
    if not sa.inspect(op.get_bind()).has_table('learner_progress'):
        op.create_table('learner_progress',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('learner_id', sa.String(length=255), nullable=False),
        sa.Column('entity_type', sa.String(length=50), server_default='paper_module', nullable=False),
        sa.Column('entity_id', sa.String(length=255), nullable=False),
        sa.Column('status', sa.String(length=50), nullable=False),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.Column('time_spent_seconds', sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_learner_progress_id'), 'learner_progress', ['id'], unique=False)
        op.create_index(op.f('ix_learner_progress_learner_id'), 'learner_progress', ['learner_id'], unique=False)
        op.create_index('ix_progress_learner_entity', 'learner_progress', ['learner_id', 'entity_type', 'entity_id'], unique=False)
    if not sa.inspect(op.get_bind()).has_table('assessment_attempts'):
        op.create_table('assessment_attempts',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('learner_id', sa.String(length=255), nullable=False),
        sa.Column('assessment_type', sa.String(length=100), nullable=False),
        sa.Column('architecture', sa.String(length=255), nullable=True),
        sa.Column('difficulty', sa.String(length=50), nullable=True),
        sa.Column('question_text', sa.Text(), nullable=True),
        sa.Column('user_answer', sa.Text(), nullable=True),
        sa.Column('correct_answer', sa.Text(), nullable=True),
        sa.Column('explanation', sa.Text(), nullable=True),
        sa.Column('score', sa.Integer(), nullable=False),
        sa.Column('attempt_count', sa.Integer(), nullable=False),
        sa.Column('is_correct', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_assessment_attempts_id'), 'assessment_attempts', ['id'], unique=False)
        op.create_index(op.f('ix_assessment_attempts_learner_id'), 'assessment_attempts', ['learner_id'], unique=False)
    if not sa.inspect(op.get_bind()).has_table('tutor_analytics'):
        op.create_table('tutor_analytics',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('learner_id', sa.String(length=255), nullable=True),
        sa.Column('architecture', sa.String(length=255), nullable=True),
        sa.Column('module', sa.String(length=255), nullable=True),
        sa.Column('reasoning_type', sa.String(length=100), nullable=True),
        sa.Column('question_count', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_tutor_analytics_id'), 'tutor_analytics', ['id'], unique=False)
        op.create_index(op.f('ix_tutor_analytics_learner_id'), 'tutor_analytics', ['learner_id'], unique=False)
    if not sa.inspect(op.get_bind()).has_table('problems'):
        op.create_table('problems',
        sa.Column('id', sa.String(length=50), nullable=False),
        sa.Column('slug', sa.String(length=100), nullable=True),
        sa.Column('title', sa.String(length=255), nullable=True),
        sa.Column('category', sa.String(length=50), nullable=True),
        sa.Column('difficulty', sa.String(length=50), nullable=True),
        sa.Column('estimated_time', sa.Integer(), nullable=True),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('tags', sa.JSON(), nullable=True),
        sa.Column('related_architectures', sa.JSON(), nullable=True),
        sa.Column('related_papers', sa.JSON(), nullable=True),
        sa.Column('related_math', sa.JSON(), nullable=True),
        sa.Column('learning_points', sa.JSON(), nullable=True),
        sa.Column('visualization_url', sa.String(length=512), nullable=True),
        sa.Column('python_template', sa.Text(), nullable=True),
        sa.Column('test_cases', sa.JSON(), nullable=True),
        sa.Column('hints', sa.JSON(), nullable=True),
        sa.Column('explanation', sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_problems_id'), 'problems', ['id'], unique=False)
        op.create_index(op.f('ix_problems_slug'), 'problems', ['slug'], unique=True)
    if not sa.inspect(op.get_bind()).has_table('dojo_submissions'):
        op.create_table('dojo_submissions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('problem_id', sa.String(length=50), nullable=False),
        sa.Column('code', sa.Text(), nullable=False),
        sa.Column('passed', sa.Boolean(), nullable=False),
        sa.Column('stdout', sa.Text(), nullable=True),
        sa.Column('stderr', sa.Text(), nullable=True),
        sa.Column('time_ms', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.Column('is_public', sa.Boolean(), server_default='false', nullable=False),
        sa.Column('review_text', sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(['problem_id'], ['problems.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_dojo_submissions_id'), 'dojo_submissions', ['id'], unique=False)
        op.create_index(op.f('ix_dojo_submissions_problem_id'), 'dojo_submissions', ['problem_id'], unique=False)
        op.create_index(op.f('ix_dojo_submissions_user_id'), 'dojo_submissions', ['user_id'], unique=False)
        op.create_index('ix_submission_created', 'dojo_submissions', ['created_at'], unique=False)
        op.create_index('ix_submission_user_problem', 'dojo_submissions', ['user_id', 'problem_id'], unique=False)
    if not sa.inspect(op.get_bind()).has_table('tasks'):
        op.create_table('tasks',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('type', sa.String(length=50), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=True),
        sa.Column('input_ref', sa.String(length=255), nullable=True),
        sa.Column('result', sa.JSON(), nullable=True),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index('ix_task_user_status', 'tasks', ['user_id', 'status'], unique=False)
    if not sa.inspect(op.get_bind()).has_table('interview_questions'):
        op.create_table('interview_questions',
        sa.Column('id', sa.String(length=50), nullable=False),
        sa.Column('question', sa.Text(), nullable=True),
        sa.Column('difficulty', sa.String(length=50), nullable=True),
        sa.Column('category', sa.String(length=100), nullable=True),
        sa.Column('companies', sa.JSON(), nullable=True),
        sa.Column('tags', sa.JSON(), nullable=True),
        sa.Column('key_points', sa.JSON(), nullable=True),
        sa.Column('expected_answer', sa.Text(), nullable=True),
        sa.Column('hints', sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_interview_questions_id'), 'interview_questions', ['id'], unique=False)
    if not sa.inspect(op.get_bind()).has_table('roadmaps'):
        op.create_table('roadmaps',
        sa.Column('id', sa.String(length=50), nullable=False),
        sa.Column('title', sa.String(length=255), nullable=True),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('nodes', sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint('id')
        )
        op.create_index(op.f('ix_roadmaps_id'), 'roadmaps', ['id'], unique=False)
    # ### commands auto generated by Alembic - please adjust! ###
    with op.batch_alter_table('learner_progress', schema=None) as batch_op:
        batch_op.create_unique_constraint('uq_progress', ['learner_id', 'entity_type', 'entity_id'])

    with op.batch_alter_table('paper_modules', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_paper_modules_paper_id'), ['paper_id'], unique=False)

    with op.batch_alter_table('tasks', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_tasks_user_id'), ['user_id'], unique=False)

    # ### end Alembic commands ###


def downgrade() -> None:
    """Downgrade schema."""
    # ### commands auto generated by Alembic - please adjust! ###
    with op.batch_alter_table('tasks', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_tasks_user_id'))

    with op.batch_alter_table('paper_modules', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_paper_modules_paper_id'))

    with op.batch_alter_table('learner_progress', schema=None) as batch_op:
        batch_op.drop_constraint('uq_progress', type_='unique')

    # ### end Alembic commands ###
