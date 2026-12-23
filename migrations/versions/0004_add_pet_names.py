"""Add pet_names table for user-curated affectionate nicknames and taste anchors.

Revision ID: 0004_add_pet_names
Revises: 0003_add_digest_deliveries
Create Date: 2026-12-23 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_add_pet_names"
down_revision: str | None = "0003_add_digest_deliveries"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Creates the `pet_names` table for curated affectionate words and taste anchors."""
    op.create_table(
        "pet_names",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("word", sa.String(length=64), nullable=False),
        sa.Column("lemma", sa.String(length=64), nullable=False),
        sa.Column("added_by", sa.BigInteger(), nullable=False),
        sa.Column("source", sa.String(length=16), server_default="manual", nullable=False),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_pet_names"),
        sa.UniqueConstraint("lemma", name="uq_pet_names_lemma"),
    )
    op.create_index("ix_pet_names_lemma", "pet_names", ["lemma"], unique=False)
    op.create_index("ix_pet_names_is_active", "pet_names", ["is_active"], unique=False)


def downgrade() -> None:
    """Drops the `pet_names` table."""
    op.drop_index("ix_pet_names_is_active", table_name="pet_names")
    op.drop_index("ix_pet_names_lemma", table_name="pet_names")
    op.drop_table("pet_names")
