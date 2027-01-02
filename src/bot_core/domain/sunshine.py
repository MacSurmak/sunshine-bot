"""Sunshine-bot domain ORM models and unified feedback math.

Responsibility:
    Defines the relational 3NF entities powering the digest engine:
    - `DailyDigest`: delivered digest record and its single `-1 / 0 / 1 / NULL` reaction.
    - `DigestFeature`: normalized recipe `(modifier_id, param_key, param_value)` inheriting
      `DailyDigest.reaction` via FK JOIN (SSOT for both adaptation and anti-repeat).
    - `WordOverride`: personal nickname dictionary (`favorite` / `blocked`, no numeric ratings).
    - `DigestDelivery`, `ShortlistLog`, `ContextNote`, `SavedPlace`.
    - `feedback_score` and `feedback_multiplier`: single universal adaptation formula
      `2 ** (sum(r) / (N + 5))` in `(0.5, 2.0)`.

Invariants:
    - Strictly uses SQLAlchemy 2.x `Mapped[...]` / `mapped_column(...)`.
    - All timestamps are stored strictly in timezone-aware UTC (`DateTime(timezone=True)`).
    - Single Source of Truth for all ratings: `daily_digests.reaction` (`-1`, `0`, `1`, or `NULL`).
    - Zero `Any`, zero `object`, zero legacy rating tables or JSON metadata blobs.

Dependencies:
    collections.abc, datetime, enum, types, typing, sqlalchemy, bot_core.domain.base.

Extension Point:
    Add new domain ORM tables in this module or sibling files under `bot_core/domain/`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time
from enum import IntEnum, StrEnum
from types import MappingProxyType
from typing import Final

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
)
from sqlalchemy.orm import Mapped, mapped_column

from bot_core.domain.base import Base, TimestampMixin


class DigestReaction(IntEnum):
    """Unified three-tier whole-digest user reaction (`-1` meh, `0` ok, `1` like)."""

    MEH = -1
    OK = 0
    LIKE = 1


REACTION_CALLBACK_MAP: Final[MappingProxyType[str, DigestReaction]] = MappingProxyType(
    {
        "meh": DigestReaction.MEH,
        "ok": DigestReaction.OK,
        "like": DigestReaction.LIKE,
    }
)
REACTION_CALLBACK_KEY: Final[MappingProxyType[DigestReaction, str]] = MappingProxyType(
    {
        DigestReaction.MEH: "meh",
        DigestReaction.OK: "ok",
        DigestReaction.LIKE: "like",
    }
)
REACTION_EMOJI: Final[MappingProxyType[int, str]] = MappingProxyType(
    {
        int(DigestReaction.MEH): "👎",
        int(DigestReaction.OK): "😐",
        int(DigestReaction.LIKE): "❤️",
    }
)
REACTION_LABEL: Final[MappingProxyType[int, str]] = MappingProxyType(
    {
        int(DigestReaction.MEH): "meh",
        int(DigestReaction.OK): "ok",
        int(DigestReaction.LIKE): "like",
    }
)

FEEDBACK_PRIOR_WEIGHT: Final[float] = 5.0


def feedback_score(reactions: Sequence[int]) -> float:
    """Returns smoothed feedback score `sum(r) / (N + 5)` in `(-1, +1)` (0.0 when empty)."""
    if not reactions:
        return 0.0
    return sum(reactions) / (len(reactions) + FEEDBACK_PRIOR_WEIGHT)


def feedback_multiplier(reactions: Sequence[int]) -> float:
    """Single universal adaptation multiplier `2 ** score` in `(0.5, 2.0)` (1.0 when unrated)."""
    return float(2.0 ** feedback_score(reactions))


class WordOverrideStatus(StrEnum):
    """Status of a manually curated nickname in `word_overrides` (no numeric ratings)."""

    FAVORITE = "favorite"
    BLOCKED = "blocked"


WORD_OVERRIDE_STATUS_EMOJI: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        WordOverrideStatus.FAVORITE.value: "❤️",
        WordOverrideStatus.BLOCKED.value: "🚫",
    }
)


class DailyDigest(TimestampMixin, Base):
    """Delivered digest record and Single Source of Truth for whole-digest reaction (`-1/0/1`)."""

    __tablename__ = "daily_digests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    digest_type: Mapped[str] = mapped_column(
        String(16),
        default="morning",
        nullable=False,
        index=True,
    )
    html_text: Mapped[str] = mapped_column(Text, nullable=False)
    reaction: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    reacted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DigestFeature(Base):
    """Normalized recipe row `(modifier_id, param_key, param_value)` for a delivered digest."""

    __tablename__ = "digest_features"
    __table_args__ = (
        Index("ix_digest_features_lookup", "modifier_id", "param_key", "param_value"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    digest_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("daily_digests.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    modifier_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    param_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    param_value: Mapped[str] = mapped_column(String(255), nullable=False)


class DigestDelivery(TimestampMixin, Base):
    """Tracks each delivered Telegram message for a shared `DailyDigest` to sync reactions."""

    __tablename__ = "digest_deliveries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    digest_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("daily_digests.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    message_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    lang: Mapped[str] = mapped_column(String(16), default="ru", nullable=False)


class ShortlistLog(TimestampMixin, Base):
    """Rolling log of offered nickname shortlists to enforce a 3-day cooldown."""

    __tablename__ = "shortlist_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    shown_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    words_json: Mapped[str] = mapped_column(Text, nullable=False)


class ContextNote(TimestampMixin, Base):
    """Admin note or reminder parsed with event date/time and injected into digest context."""

    __tablename__ = "context_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    author_telegram_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    event_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    event_time: Mapped[time | None] = mapped_column(Time, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_done: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)


class SavedPlace(TimestampMixin, Base):
    """DB-backed weather and digest location with a switchable `is_current` active focus."""

    __tablename__ = "saved_places"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    query_city: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_current: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    sort_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class WordOverride(TimestampMixin, Base):
    """Personal nickname dictionary (`favorite` / `blocked`) without separate numeric ratings."""

    __tablename__ = "word_overrides"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    word: Mapped[str] = mapped_column(String(64), nullable=False)
    lemma: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    gender: Mapped[str] = mapped_column(String(8), default="unknown", nullable=False)
    status: Mapped[str] = mapped_column(
        String(16),
        default=WordOverrideStatus.FAVORITE.value,
        nullable=False,
        index=True,
    )
