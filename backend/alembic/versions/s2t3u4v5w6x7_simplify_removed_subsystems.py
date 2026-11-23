"""Drop unused hosted evaluation, evaluator library, and worker heartbeat tables.

Revision ID: s2t3u4v5w6x7
Revises: r1s2t3u4v5w6
"""

from alembic import op
import sqlalchemy as sa

revision = "s2t3u4v5w6x7"
down_revision = "r1s2t3u4v5w6"
branch_labels = None
depends_on = None


def upgrade():
    # Remove retired hosted evaluation runs before dropping dataset/evaluator tables.
    op.execute(
        sa.text(
            "DELETE FROM evaluation_runs "
            "WHERE COALESCE(config->>'source', '') NOT IN ('sdk_local', 'sdk_submission')"
        )
    )
    op.drop_index(
        "ix_evaluation_runs_source_run_id",
        table_name="evaluation_runs",
        if_exists=True,
    )
    op.drop_column("evaluation_runs", "source_run_id")
    op.drop_column("evaluation_runs", "dataset_revision_id")

    for table in (
        "evaluation_scores",
        "evaluator_versions",
        "evaluators",
        "evaluation_checkpoints",
        "evaluation_executions",
        "dataset_revisions",
        "evaluation_datasets",
        "worker_heartbeats",
    ):
        op.drop_table(table)


def downgrade():
    raise NotImplementedError(
        "Destructive cleanup migration cannot be downgraded; restore from database backup."
    )
