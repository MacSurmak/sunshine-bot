"""Drop unused user_id foreign key from shared daily_digests table.

Revision ID: 0007_drop_daily_digest_user_id
Revises: 0006_unify_word_ratings
Create Date: 2026-12-28 02:20:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_drop_daily_digest_user_id"
down_revision: str | None = "0006_unify_word_ratings"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Removes the legacy single-owner user_id column from shared daily_digests."""
    with op.batch_alter_table("daily_digests") as batch_op:
        batch_op.drop_index("ix_daily_digests_user_id")
        batch_op.drop_column("user_id")


def downgrade() -> None:
    """Restores nullable user_id column on daily_digests for rollback."""
    with op.batch_alter_table("daily_digests") as batch_op:
        batch_op.add_column(
            sa.Column(
                "user_id",
                sa.Integer(),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=True,
            ),
        )
        batch_op.create_index("ix_daily_digests_user_id", ["user_id"], unique=False)
