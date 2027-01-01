"""Migrate daily_digests reactions from 5-point scale to 3-tier whole-digest reactions.

Revision ID: 0008_migrate_digest_reactions_to_3_tier
Revises: 0007_drop_daily_digest_user_id
Create Date: 2027-01-01 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_migrate_digest_reactions_to_3_tier"
down_revision: str | None = "0007_drop_daily_digest_user_id"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Converts legacy 1..5 digest reactions in-place to like/ok/meh/none."""
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = 'like', reaction_weight = 1.0 "
            "WHERE reaction IN ('4', '5')"
        )
    )
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = 'ok', reaction_weight = 0.0 "
            "WHERE reaction = '3'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = 'meh', reaction_weight = -1.0 "
            "WHERE reaction IN ('1', '2')"
        )
    )
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = 'none', reaction_weight = 0.0 "
            "WHERE reaction NOT IN ('like', 'ok', 'meh', 'none')"
        )
    )


def downgrade() -> None:
    """Maps 3-tier reactions back to 5-point equivalents for rollback."""
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = '5', reaction_weight = 1.0 "
            "WHERE reaction = 'like'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = '3', reaction_weight = 0.0 "
            "WHERE reaction = 'ok'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = '1', reaction_weight = 1.0 "
            "WHERE reaction = 'meh'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE daily_digests "
            "SET reaction = 'none', reaction_weight = 0.0 "
            "WHERE reaction NOT IN ('1', '2', '3', '4', '5', 'none')"
        )
    )
