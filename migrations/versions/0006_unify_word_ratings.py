"""Unify pet_names and digest ratings into a single word_ratings table.

Revision ID: 0006_unify_word_ratings
Revises: 0005_add_pet_name_gender
Create Date: 2026-12-28 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_unify_word_ratings"
down_revision: str | None = "0005_add_pet_name_gender"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Creates `word_ratings`, migrates `pet_names` (rating=5) and rated digests, drops `pet_names`."""
    op.create_table(
        "word_ratings",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("word", sa.String(length=64), nullable=False),
        sa.Column("lemma", sa.String(length=64), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("gender", sa.String(length=8), server_default="unknown", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_word_ratings"),
        sa.UniqueConstraint("lemma", name="uq_word_ratings_lemma"),
    )
    op.create_index("ix_word_ratings_lemma", "word_ratings", ["lemma"], unique=False)
    op.create_index("ix_word_ratings_rating", "word_ratings", ["rating"], unique=False)

    op.execute(
        sa.text(
            """
            INSERT INTO word_ratings (word, lemma, rating, gender, created_at, updated_at)
            SELECT word, LOWER(TRIM(lemma)), 5, gender, created_at, updated_at
            FROM pet_names
            WHERE is_active = TRUE
            """
        )
    )

    op.execute(
        sa.text(
            """
            INSERT INTO word_ratings (word, lemma, rating, gender, created_at, updated_at)
            SELECT
                CASE
                    WHEN TRIM(d.display_word) <> '' THEN TRIM(d.display_word)
                    ELSE TRIM(d.base_word)
                END AS word,
                LOWER(TRIM(d.base_word)) AS lemma,
                CAST(d.reaction AS INTEGER) AS rating,
                'unknown' AS gender,
                d.created_at,
                d.updated_at
            FROM daily_digests d
            WHERE d.id IN (
                SELECT MAX(d2.id)
                FROM daily_digests d2
                WHERE TRIM(d2.base_word) <> ''
                  AND d2.reaction IN ('1', '2', '3', '4', '5')
                GROUP BY LOWER(TRIM(d2.base_word))
            )
              AND NOT EXISTS (
                  SELECT 1
                  FROM word_ratings w
                  WHERE w.lemma = LOWER(TRIM(d.base_word))
              )
            """
        )
    )

    op.drop_index("ix_pet_names_is_active", table_name="pet_names")
    op.drop_index("ix_pet_names_lemma", table_name="pet_names")
    op.drop_table("pet_names")


def downgrade() -> None:
    """Restores `pet_names` from 5-rated `word_ratings` rows and drops `word_ratings`."""
    op.create_table(
        "pet_names",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("word", sa.String(length=64), nullable=False),
        sa.Column("lemma", sa.String(length=64), nullable=False),
        sa.Column("added_by", sa.BigInteger(), nullable=False),
        sa.Column("source", sa.String(length=16), server_default="manual", nullable=False),
        sa.Column("gender", sa.String(length=8), server_default="unknown", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("TRUE"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_pet_names"),
        sa.UniqueConstraint("lemma", name="uq_pet_names_lemma"),
    )
    op.create_index("ix_pet_names_lemma", "pet_names", ["lemma"], unique=False)
    op.create_index("ix_pet_names_is_active", "pet_names", ["is_active"], unique=False)

    op.execute(
        sa.text(
            """
            INSERT INTO pet_names (word, lemma, added_by, source, gender, is_active, created_at, updated_at)
            SELECT word, lemma, 0, 'manual', gender, TRUE, created_at, updated_at
            FROM word_ratings
            WHERE rating = 5
            """
        )
    )

    op.drop_index("ix_word_ratings_rating", table_name="word_ratings")
    op.drop_index("ix_word_ratings_lemma", table_name="word_ratings")
    op.drop_table("word_ratings")
