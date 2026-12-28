"""Transactional repository for core User records.

Responsibility:
    Encapsulates all queries and mutations on the `users` table: lookup, creation,
    language/timezone updates, active/authorized/banned toggles, debounced
    `last_seen_at` updates, user search by ID/username/name, and paginated listing.

Invariants:
    - Operates strictly on the injected `AsyncSession`.
    - Zero raw SQL string interpolation; 100% SQLAlchemy ORM expressions.
    - Ephemeral UI screen IDs are NOT stored here (they live in internal Redis).

Dependencies:
    sqlalchemy, dataclasses, datetime, bot_core.domain.enums, bot_core.domain.models.

Extension Point:
    Extend with domain-specific user filters or compose alongside feature repos.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import ColumnElement, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.enums import UserRole
from bot_core.domain.models import User
from bot_core.domain.pagination import compute_page_bounds


@dataclass(frozen=True, slots=True)
class UserStats:
    """Immutable aggregate counts for the admin dashboard."""

    total_users: int
    active_users: int


class UserRepository:
    """SQLAlchemy async repository for the `users` table."""

    def __init__(self, session: AsyncSession) -> None:
        """Binds the repository to an active AsyncSession."""
        self._session = session

    async def get_by_telegram_id(self, telegram_id: int) -> User | None:
        """Fetches a user by Telegram ID, or None if not registered."""
        stmt = select(User).where(User.telegram_id == telegram_id)
        return await self._session.scalar(stmt)

    async def create(
        self,
        *,
        telegram_id: int,
        username: str | None,
        full_name: str,
        role: UserRole,
        lang: str,
        is_authorized: bool,
        timezone: str = "UTC",
    ) -> User:
        """Creates and flushes a new User record with UTC timestamps."""
        user = User(
            telegram_id=telegram_id,
            username=username,
            full_name=full_name,
            role=role.value,
            lang=lang,
            timezone=timezone,
            is_active=True,
            is_authorized=is_authorized,
            is_banned=False,
            last_seen_at=datetime.now(tz=UTC),
        )
        self._session.add(user)
        await self._session.flush()
        return user

    async def set_language(self, telegram_id: int, lang: str) -> None:
        """Updates the user's preferred interface language."""
        stmt = update(User).where(User.telegram_id == telegram_id).values(lang=lang)
        await self._session.execute(stmt)

    async def set_timezone(self, telegram_id: int, timezone: str) -> None:
        """Updates the user's IANA timezone identifier (e.g. 'Europe/Moscow')."""
        stmt = (
            update(User)
            .where(User.telegram_id == telegram_id)
            .values(timezone=timezone)
        )
        await self._session.execute(stmt)

    async def set_active(self, telegram_id: int, *, is_active: bool) -> None:
        """Updates whether the bot can deliver messages to this user."""
        stmt = (
            update(User)
            .where(User.telegram_id == telegram_id)
            .values(is_active=is_active)
        )
        await self._session.execute(stmt)

    async def set_authorized(self, telegram_id: int, *, is_authorized: bool) -> None:
        """Updates whether the user passes AuthMiddleware in restricted modes."""
        stmt = (
            update(User)
            .where(User.telegram_id == telegram_id)
            .values(is_authorized=is_authorized)
        )
        await self._session.execute(stmt)

    async def set_banned(self, telegram_id: int, *, is_banned: bool) -> None:
        """Updates whether the user is hard-banned across all auth modes."""
        stmt = (
            update(User)
            .where(User.telegram_id == telegram_id)
            .values(is_banned=is_banned)
        )
        await self._session.execute(stmt)

    async def touch_last_seen(self, telegram_id: int) -> None:
        """Records the current UTC timestamp as the user's last activity."""
        stmt = (
            update(User)
            .where(User.telegram_id == telegram_id)
            .values(last_seen_at=datetime.now(tz=UTC))
        )
        await self._session.execute(stmt)

    async def get_stats(self) -> UserStats:
        """Computes total and active non-banned user counts."""
        total = await self._session.scalar(select(func.count(User.id)))
        active = await self._session.scalar(
            select(func.count(User.id)).where(
                User.is_active.is_(True),
                User.is_banned.is_(False),
            )
        )
        return UserStats(
            total_users=0 if total is None else int(total),
            active_users=0 if active is None else int(active),
        )

    async def list_page(self, *, page: int, page_size: int) -> tuple[list[User], int]:
        """Returns a clamped 1-indexed page of users ordered by ID and the total user count."""
        raw_total = await self._session.scalar(select(func.count(User.id)))
        total = 0 if raw_total is None else int(raw_total)
        _, _, offset = compute_page_bounds(total, page=page, page_size=page_size)
        stmt = select(User).order_by(User.id.asc()).offset(offset).limit(page_size)
        rows = list((await self._session.scalars(stmt)).all())
        return rows, total

    async def list_active_recipients(self) -> list[User]:
        """Returns all active, authorized, non-banned users for scheduled digests."""
        stmt = (
            select(User)
            .where(
                User.is_active.is_(True),
                User.is_authorized.is_(True),
                User.is_banned.is_(False),
            )
            .order_by(User.id.asc())
        )
        return list((await self._session.scalars(stmt)).all())

    async def search_users(self, query: str, *, limit: int = 10) -> list[User]:
        """Searches users by exact Telegram ID, `@username`, or `full_name` substring."""
        cleaned = query.strip()
        if not cleaned:
            return []

        handle = cleaned.lstrip("@")
        pattern = f"%{handle}%"
        conditions: list[ColumnElement[bool]] = [
            User.username.ilike(pattern),
            User.full_name.ilike(pattern),
        ]
        if cleaned.isdigit():
            conditions.insert(0, User.telegram_id == int(cleaned))

        stmt = (
            select(User)
            .where(or_(*conditions))
            .order_by(User.id.asc())
            .limit(limit)
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_active_telegram_ids(self) -> list[int]:
        """Returns Telegram IDs of all active, authorized, non-banned users for broadcasts."""
        stmt = select(User.telegram_id).where(
            User.is_active.is_(True),
            User.is_authorized.is_(True),
            User.is_banned.is_(False),
        )
        return list((await self._session.scalars(stmt)).all())
