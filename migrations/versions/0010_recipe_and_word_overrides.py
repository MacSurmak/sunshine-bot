"""Replace legacy digest JSON and word_ratings with digest_features and word_overrides.

Revision ID: 0010_recipe_and_word_overrides
Revises: 0009_unify_ratings_minus1_0_1
Create Date: 2027-01-02 00:00:00.000000+00:00
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from types import MappingProxyType
from typing import Final

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import Connection

revision: str = "0010_recipe_and_word_overrides"
down_revision: str | None = "0009_unify_ratings_minus1_0_1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REACTION_TO_INT: Final[MappingProxyType[str, int]] = MappingProxyType(
    {
        "like": 1,
        "ok": 0,
        "meh": -1,
    }
)


def _create_new_tables() -> None:
    op.create_table(
        "digest_features",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("digest_id", sa.Integer(), nullable=False),
        sa.Column("modifier_id", sa.String(length=64), nullable=False),
        sa.Column("param_key", sa.String(length=64), nullable=False),
        sa.Column("param_value", sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(["digest_id"], ["daily_digests.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_digest_features_digest_id", "digest_features", ["digest_id"])
    op.create_index("ix_digest_features_modifier_id", "digest_features", ["modifier_id"])
    op.create_index("ix_digest_features_param_key", "digest_features", ["param_key"])
    op.create_index(
        "ix_digest_features_lookup",
        "digest_features",
        ["modifier_id", "param_key", "param_value"],
    )

    op.create_table(
        "word_overrides",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("word", sa.String(length=64), nullable=False),
        sa.Column("lemma", sa.String(length=64), nullable=False),
        sa.Column("gender", sa.String(length=8), nullable=False, server_default="unknown"),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_word_overrides_lemma", "word_overrides", ["lemma"], unique=True)
    op.create_index("ix_word_overrides_status", "word_overrides", ["status"])


def _collect_json_features(
    weather_json: str,
    seen: set[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    if not weather_json.strip():
        return []
    try:
        parsed = json.loads(weather_json)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict):
        return []

    out: list[tuple[str, str, str]] = []
    raw_mods = parsed.get("modifiers")
    if isinstance(raw_mods, list):
        for mod_id in raw_mods:
            if isinstance(mod_id, str) and mod_id.strip():
                triple = (mod_id.strip(), "active", "1")
                if triple not in seen:
                    seen.add(triple)
                    out.append(triple)

    raw_tags = parsed.get("history_tags")
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            if not isinstance(tag, dict):
                continue
            mod_id = tag.get("modifier_id")
            key = tag.get("key")
            val = tag.get("value")
            if isinstance(mod_id, str) and isinstance(key, str) and isinstance(val, str):
                triple = (mod_id.strip(), key.strip(), val.strip()[:255])
                if triple[0] and triple[1] and triple[2] and triple not in seen:
                    seen.add(triple)
                    out.append(triple)
    return out


def _backfill_digest_features(conn: Connection) -> None:
    digest_rows = conn.execute(
        sa.text(
            "SELECT id, base_word, display_word, word_source, weather_json "
            "FROM daily_digests ORDER BY id ASC"
        )
    ).fetchall()

    inserts: list[dict[str, int | str]] = []
    for digest_id, base_word, display_word, word_source, weather_json in digest_rows:
        did = int(digest_id)
        seen: set[tuple[str, str, str]] = set()
        nick_rows: list[tuple[str, str, str]] = []
        clean_base = str(base_word or "").strip().lower()
        clean_display = str(display_word or "").strip().lower()
        clean_source = str(word_source or "").strip().lower()
        if clean_base:
            nick_rows.append(("nickname", "active", "1"))
            nick_rows.append(("nickname", "word", clean_base))
            if clean_display:
                nick_rows.append(("nickname", "display_word", clean_display))
            if clean_source and clean_source != "none":
                nick_rows.append(("nickname", "word_source", clean_source))
        for triple in nick_rows:
            if triple not in seen:
                seen.add(triple)
                inserts.append(
                    {
                        "digest_id": did,
                        "modifier_id": triple[0],
                        "param_key": triple[1],
                        "param_value": triple[2],
                    }
                )
        for triple in _collect_json_features(str(weather_json or ""), seen):
            inserts.append(
                {
                    "digest_id": did,
                    "modifier_id": triple[0],
                    "param_key": triple[1],
                    "param_value": triple[2],
                }
            )

    if inserts:
        conn.execute(
            sa.text(
                "INSERT INTO digest_features (digest_id, modifier_id, param_key, param_value) "
                "VALUES (:digest_id, :modifier_id, :param_key, :param_value)"
            ),
            inserts,
        )


def _backfill_word_overrides(conn: Connection) -> None:
    wr_rows = conn.execute(
        sa.text(
            "SELECT word, lemma, rating, gender, created_at, updated_at "
            "FROM word_ratings ORDER BY id ASC"
        )
    ).fetchall()
    for word, lemma, rating, gender, created_at, updated_at in wr_rows:
        int_rating = int(rating)
        if int_rating >= 1:
            status = "favorite"
        elif int_rating <= -1:
            status = "blocked"
        else:
            continue
        conn.execute(
            sa.text(
                "INSERT INTO word_overrides (word, lemma, gender, status, created_at, updated_at) "
                "VALUES (:word, :lemma, :gender, :status, :created_at, :updated_at)"
            ),
            {
                "word": str(word),
                "lemma": str(lemma).strip().lower(),
                "gender": str(gender or "unknown"),
                "status": status,
                "created_at": created_at,
                "updated_at": updated_at,
            },
        )


def _migrate_daily_digests_columns(conn: Connection) -> None:
    op.add_column("daily_digests", sa.Column("reaction_int", sa.Integer(), nullable=True))
    reaction_rows = conn.execute(sa.text("SELECT id, reaction FROM daily_digests")).fetchall()
    for digest_id, reaction_str in reaction_rows:
        mapped = _REACTION_TO_INT.get(str(reaction_str or "").strip().lower())
        if mapped is not None:
            conn.execute(
                sa.text("UPDATE daily_digests SET reaction_int = :val WHERE id = :id"),
                {"val": mapped, "id": int(digest_id)},
            )

    dropped_cols = {
        "base_word",
        "display_word",
        "word_source",
        "weather_json",
        "reaction_weight",
        "reaction",
    }
    inspector = sa.inspect(conn)
    for idx in inspector.get_indexes("daily_digests"):
        idx_name = idx.get("name")
        idx_cols = set(idx.get("column_names") or ())
        if idx_name and (idx_cols & dropped_cols):
            op.drop_index(idx_name, table_name="daily_digests")

    with op.batch_alter_table("daily_digests") as batch_op:
        batch_op.drop_column("base_word")
        batch_op.drop_column("display_word")
        batch_op.drop_column("word_source")
        batch_op.drop_column("weather_json")
        batch_op.drop_column("reaction_weight")
        batch_op.drop_column("reaction")

    with op.batch_alter_table("daily_digests") as batch_op:
        batch_op.alter_column("reaction_int", new_column_name="reaction")

    op.create_index("ix_daily_digests_reaction", "daily_digests", ["reaction"])


def upgrade() -> None:
    """Migrates legacy daily_digests/word_ratings to normalized digest_features and word_overrides."""
    _create_new_tables()
    conn = op.get_bind()
    _backfill_digest_features(conn)
    _backfill_word_overrides(conn)
    _migrate_daily_digests_columns(conn)
    op.drop_table("word_ratings")


def downgrade() -> None:
    """Irreversible unification migration."""
    msg = "Downgrade from 0010_recipe_and_word_overrides is intentionally unsupported."
    raise RuntimeError(msg)
