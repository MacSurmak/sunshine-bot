"""Sunshine-bot domain ORM models for digests, shortlist cooldowns, notes, places, and word ratings.

Responsibility:
    Defines the relational 3NF entities powering the digest engine,
    unified word rating store, 3-day shortlist deduplication,
    LLM-parsed admin context notes, and DB-backed saved weather/digest locations.

Invariants:
    - Strictly uses SQLAlchemy 2.x `Mapped[...]` / `mapped_column(...)`.
    - All timestamps are stored strictly in timezone-aware UTC (`DateTime(timezone=True)`).
    - `DailyDigest` stores both `base_word` (exact lemma from `.npz`
      for sampler learning) and `display_word` (adapted form used in the message).
    - `WordRating` stores manual word seeds on the universal `-1 / 0 / 1` scale,
      whether rated via digest buttons or added directly (default rating 5).
    - `SavedPlace` stores user-managed locations (coordinates or city query) with
      a single active `is_current=True` focus location for morning digests.

Dependencies:
    datetime, enum, sqlalchemy, bot_core.domain.base.

Extension Point:
    Add new domain ORM tables (e.g. structured inbound context and feedback logs)
    in this module or sibling files under `bot_core/domain/`.
"""

from __future__ import annotations

from datetime import date, datetime, time
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Time,
)
from sqlalchemy.orm import Mapped, mapped_column

from bot_core.domain.base import Base, TimestampMixin


class DigestReaction(StrEnum):
    """Three-tier whole-digest user reaction attached to a delivered digest."""

    NONE = "none"
    LIKE = "like"
    OK = "ok"
    MEH = "meh"


class DailyDigest(TimestampMixin, Base):
    """Delivered digest record linking chosen nickname, weather snapshot, and user reaction."""

    __tablename__ = "daily_digests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    digest_type: Mapped[str] = mapped_column(
        String(16),
        default="morning",
        nullable=False,
        index=True,
    )
    base_word: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    display_word: Mapped[str] = mapped_column(String(64), nullable=False)
    word_source: Mapped[str] = mapped_column(String(16), nullable=False)
    html_text: Mapped[str] = mapped_column(Text, nullable=False)
    weather_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    reaction: Mapped[str] = mapped_column(
        String(16),
        default=DigestReaction.NONE.value,
        nullable=False,
        index=True,
    )
    reaction_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    reacted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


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


WORD_RATING_MEH: Final[int] = -1
WORD_RATING_OK: Final[int] = 0
WORD_RATING_LIKE: Final[int] = 1
WORD_RATING_EMOJI: Final[MappingProxyType[int, str]] = MappingProxyType(
    {
        WORD_RATING_MEH: "👎",
        WORD_RATING_OK: "👌",
        WORD_RATING_LIKE: "❤️",
    }
)


class WordRating(TimestampMixin, Base):
    """Manual rated word seed (`-1`=👎, `0`=👌, `1`=❤️) complementing `daily_digests` SSOT."""

    __tablename__ = "word_ratings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    word: Mapped[str] = mapped_column(String(64), nullable=False)
    lemma: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    rating: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    gender: Mapped[str] = mapped_column(String(8), default="unknown", nullable=False)
