"""Initial sunshine-bot schema: users, invites, daily_digests, shortlist_logs, context_notes.

Revision ID: 0001_initial_core
Revises:
Create Date: 2026-12-16 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_core"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Creates the complete initial schema for sunshine-bot in a single clean migration."""
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("telegram_id", sa.BigInteger(), nullable=False),
        sa.Column("username", sa.String(length=255), nullable=True),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("lang", sa.String(length=10), nullable=False),
        sa.Column("timezone", sa.String(length=64), server_default="UTC", nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("is_authorized", sa.Boolean(), nullable=False),
        sa.Column(
            "is_banned",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("telegram_id", name="uq_users_telegram_id"),
    )
    op.create_index("ix_users_telegram_id", "users", ["telegram_id"], unique=True)
    op.create_index("ix_users_is_active", "users", ["is_active"], unique=False)
    op.create_index("ix_users_is_banned", "users", ["is_banned"], unique=False)

    op.create_table(
        "invites",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("token", sa.String(length=64), nullable=False),
        sa.Column("created_by", sa.BigInteger(), nullable=False),
        sa.Column("used_by_user_id", sa.Integer(), nullable=True),
        sa.Column("is_used", sa.Boolean(), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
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
            ["used_by_user_id"],
            ["users.id"],
            name="fk_invites_used_by_user_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_invites"),
        sa.UniqueConstraint("token", name="uq_invites_token"),
    )
    op.create_index("ix_invites_token", "invites", ["token"], unique=True)
    op.create_index("ix_invites_is_used", "invites", ["is_used"], unique=False)

    op.create_table(
        "daily_digests",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("digest_type", sa.String(length=16), server_default="morning", nullable=False),
        sa.Column("base_word", sa.String(length=64), nullable=False),
        sa.Column("display_word", sa.String(length=64), nullable=False),
        sa.Column("word_source", sa.String(length=16), nullable=False),
        sa.Column("html_text", sa.Text(), nullable=False),
        sa.Column("weather_json", sa.Text(), server_default="{}", nullable=False),
        sa.Column("reaction", sa.String(length=16), server_default="none", nullable=False),
        sa.Column("reaction_weight", sa.Float(), server_default="0.0", nullable=False),
        sa.Column("reacted_at", sa.DateTime(timezone=True), nullable=True),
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
            ["user_id"],
            ["users.id"],
            name="fk_daily_digests_user_id_users",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_daily_digests"),
    )
    op.create_index("ix_daily_digests_user_id", "daily_digests", ["user_id"], unique=False)
    op.create_index("ix_daily_digests_digest_type", "daily_digests", ["digest_type"], unique=False)
    op.create_index("ix_daily_digests_base_word", "daily_digests", ["base_word"], unique=False)
    op.create_index("ix_daily_digests_reaction", "daily_digests", ["reaction"], unique=False)

    op.create_table(
        "shortlist_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("shown_date", sa.Date(), nullable=False),
        sa.Column("words_json", sa.Text(), nullable=False),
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
        sa.PrimaryKeyConstraint("id", name="pk_shortlist_logs"),
    )
    op.create_index("ix_shortlist_logs_shown_date", "shortlist_logs", ["shown_date"], unique=False)

    op.create_table(
        "context_notes",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("author_telegram_id", sa.BigInteger(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("event_date", sa.Date(), nullable=True),
        sa.Column("event_time", sa.Time(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_done", sa.Boolean(), server_default=sa.text("false"), nullable=False),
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
        sa.PrimaryKeyConstraint("id", name="pk_context_notes"),
    )
    op.create_index("ix_context_notes_event_date", "context_notes", ["event_date"], unique=False)
    op.create_index("ix_context_notes_is_done", "context_notes", ["is_done"], unique=False)


def downgrade() -> None:
    """Drops all sunshine-bot tables in reverse dependency order."""
    op.drop_index("ix_context_notes_is_done", table_name="context_notes")
    op.drop_index("ix_context_notes_event_date", table_name="context_notes")
    op.drop_table("context_notes")
    op.drop_index("ix_shortlist_logs_shown_date", table_name="shortlist_logs")
    op.drop_table("shortlist_logs")
    op.drop_index("ix_daily_digests_reaction", table_name="daily_digests")
    op.drop_index("ix_daily_digests_base_word", table_name="daily_digests")
    op.drop_index("ix_daily_digests_digest_type", table_name="daily_digests")
    op.drop_index("ix_daily_digests_user_id", table_name="daily_digests")
    op.drop_table("daily_digests")
    op.drop_index("ix_invites_is_used", table_name="invites")
    op.drop_index("ix_invites_token", table_name="invites")
    op.drop_table("invites")
    op.drop_index("ix_users_is_banned", table_name="users")
    op.drop_index("ix_users_is_active", table_name="users")
    op.drop_index("ix_users_telegram_id", table_name="users")
    op.drop_table("users")
