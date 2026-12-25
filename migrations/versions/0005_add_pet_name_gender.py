"""Add grammatical gender column to pet_names table.

Revision ID: 0005_add_pet_name_gender
Revises: 0004_add_pet_names
Create Date: 2026-12-25 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_add_pet_name_gender"
down_revision: str | None = "0004_add_pet_names"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Adds `gender` (`masc`, `femn`, `neut`, `unknown`) to `pet_names`."""
    op.add_column(
        "pet_names",
        sa.Column("gender", sa.String(length=8), server_default="unknown", nullable=False),
    )


def downgrade() -> None:
    """Drops `gender` column from `pet_names`."""
    op.drop_column("pet_names", "gender")
