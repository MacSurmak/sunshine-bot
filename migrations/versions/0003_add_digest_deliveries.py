"""Add digest_deliveries table for cross-chat reaction synchronization.

Revision ID: 0003_add_digest_deliveries
Revises: 0002_add_saved_places
Create Date: 2026-12-19 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_add_digest_deliveries"
down_revision: str | None = "0002_add_saved_places"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Creates the `digest_deliveries` table mapping digests to delivered Telegram messages."""
    op.create_table(
        "digest_deliveries",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("digest_id", sa.Integer(), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("message_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "is_admin",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("lang", sa.String(length=16), server_default="ru", nullable=False),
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
        sa.ForeignKeyConstraint(
            ["digest_id"],
            ["daily_digests.id"],
            name="fk_digest_deliveries_digest_id_daily_digests",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_digest_deliveries"),
    )
    op.create_index(
        "ix_digest_deliveries_digest_id",
        "digest_deliveries",
        ["digest_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drops the `digest_deliveries` table."""
    op.drop_index("ix_digest_deliveries_digest_id", table_name="digest_deliveries")
    op.drop_table("digest_deliveries")
