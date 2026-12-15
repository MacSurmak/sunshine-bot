"""Core relational ORM entities for the bot template (3NF, zero business logic).

Responsibility:
    Defines the minimal universal tables required by any Telegram bot:
    - `User`: identity, role, language, IANA timezone, and activity/auth/ban status.
      (Ephemeral UI state like active screen message IDs lives in internal Redis.)
    - `Invite`: single-use invitation tokens for `invite_only` authorization mode.

Invariants:
    - Strictly uses SQLAlchemy 2.x `Mapped[...]` / `mapped_column(...)`.
    - All timestamps are stored as timezone-aware UTC (`DateTime(timezone=True)`).
    - Zero project-specific columns belong in this core module.

Dependencies:
    sqlalchemy, bot_core.domain.enums, bot_core.domain.base.

Extension Point:
    Add new project-specific ORM models in separate files under `bot_core/domain/`
    and import them in `migrations/env.py` so Alembic autogenerate detects them.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from bot_core.domain.base import Base, TimestampMixin
from bot_core.domain.enums import UserRole


class User(TimestampMixin, Base):
    """Persistent Telegram user record with localization, timezone, and access flags."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    telegram_id: Mapped[int] = mapped_column(BigInteger, unique=True, nullable=False, index=True)
    username: Mapped[str | None] = mapped_column(String(255), nullable=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default=UserRole.USER.value, nullable=False)
    lang: Mapped[str] = mapped_column(String(10), default="ru", nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), default="UTC", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    is_authorized: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_banned: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    @property
    def is_admin(self) -> bool:
        """Returns True when the user holds the ADMIN role."""
        return self.role == UserRole.ADMIN.value


class Invite(TimestampMixin, Base):
    """Single-use deep-link invitation token for invite-only bots."""

    __tablename__ = "invites"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    created_by: Mapped[int] = mapped_column(BigInteger, nullable=False)
    used_by_user_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    is_used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
