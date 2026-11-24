"""Drop unused routing_reason column from runs table.

Revision ID: t3u4v5w6x7y8
Revises: s2t3u4v5w6x7
"""

from alembic import op
import sqlalchemy as sa

revision = "t3u4v5w6x7y8"
down_revision = "s2t3u4v5w6x7"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_column("runs", "routing_reason")


def downgrade():
    op.add_column(
        "runs",
        sa.Column("routing_reason", sa.String(length=64), nullable=True),
    )
