"""Unify word_ratings to universal -1/0/1 scale matching whole-digest reactions.

Revision ID: 0009_unify_ratings_minus1_0_1
Revises: 0008_migrate_digest_reactions_to_3_tier
Create Date: 2027-01-02 01:15:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009_unify_ratings_minus1_0_1"
down_revision: str | None = "0008_migrate_digest_reactions_to_3_tier"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Converts legacy 1..5 word ratings atomically to -1 (meh), 0 (ok), 1 (like)."""
    op.execute(
        sa.text(
            "UPDATE word_ratings "
            "SET rating = CASE "
            "    WHEN rating >= 4 THEN 1 "
            "    WHEN rating = 3 THEN 0 "
            "    ELSE -1 "
            "END"
        )
    )


def downgrade() -> None:
    """Maps -1/0/1 word ratings back to 5-point equivalents for rollback."""
    op.execute(
        sa.text(
            "UPDATE word_ratings "
            "SET rating = CASE "
            "    WHEN rating >= 1 THEN 5 "
            "    WHEN rating = 0 THEN 3 "
            "    ELSE 1 "
            "END"
        )
    )
