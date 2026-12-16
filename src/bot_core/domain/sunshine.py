"""Sunshine-bot domain ORM models for digests, shortlist cooldowns, and context notes.

Responsibility:
    Defines the relational 3NF entities powering the morning/evening digest engine,
    reaction-calibrated nickname history, 3-day shortlist deduplication, and
    LLM-parsed admin context notes.

Invariants:
    - Strictly uses SQLAlchemy 2.x `Mapped[...]` / `mapped_column(...)`.
    - All timestamps are stored strictly in timezone-aware UTC (`DateTime(timezone=True)`).
    - `DailyDigest` stores both `base_word` (exact OpenCorpora lemma from `.npz`
      for sampler learning) and `display_word` (adapted form used in the message).
    - `DailyDigest.digest_type` supports both `morning` and future `evening` digests.

Dependencies:
    datetime, enum, sqlalchemy, bot_core.domain.base.

Extension Point:
    Add Phase 2/3 tables (e.g. cartographic data logs, Immich photo memory history)
    in this module or sibling files under `bot_core/domain/`.
"""

from __future__ import annotations

from datetime import date, datetime, time
from enum import StrEnum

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


class DigestType(StrEnum):
    """Scheduled digest slot type (extensible to evening reminders)."""

    MORNING = "morning"
    EVENING = "evening"


class DigestReaction(StrEnum):
    """User reaction attached to a delivered digest."""

    NONE = "none"
    HEART = "heart"
    LAUGH = "laugh"
    DISLIKE = "dislike"


class DailyDigest(TimestampMixin, Base):
    """Delivered digest record linking chosen nickname, weather snapshot, and user reaction."""

    __tablename__ = "daily_digests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    digest_type: Mapped[str] = mapped_column(
        String(16),
        default=DigestType.MORNING.value,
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
