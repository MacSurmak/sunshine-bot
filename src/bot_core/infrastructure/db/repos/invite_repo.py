"""Repository for single-use deep-link invitation tokens.

Responsibility:
    Creates cryptographically random invite tokens, lists active unused invites,
    revokes unused invites, and atomically redeems them on `/start inv_<token>`.

Invariants:
    - Tokens are generated using `secrets.token_urlsafe(16)`.
    - Redemption checks `is_used IS FALSE` inside the active transaction to prevent
      double redemption.

Dependencies:
    secrets, datetime, sqlalchemy, bot_core.domain.models.

Extension Point:
    Extend with expiration timestamps or role-scoped invites if needed.
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.models import Invite


class InviteRepository:
    """SQLAlchemy async repository for the `invites` table."""

    def __init__(self, session: AsyncSession) -> None:
        """Binds the repository to an active AsyncSession."""
        self._session = session

    async def create(self, *, created_by: int) -> Invite:
        """Generates and persists a new single-use invitation token."""
        invite = Invite(
            token=secrets.token_urlsafe(16),
            created_by=created_by,
            is_used=False,
        )
        self._session.add(invite)
        await self._session.flush()
        return invite

    async def list_active(self, *, limit: int = 10) -> list[Invite]:
        """Returns up to `limit` newest unused invitation tokens."""
        stmt = (
            select(Invite)
            .where(Invite.is_used.is_(False))
            .order_by(Invite.id.desc())
            .limit(limit)
        )
        return list((await self._session.scalars(stmt)).all())

    async def revoke(self, invite_id: int) -> bool:
        """Deletes an unused invite by ID; returns True if an unused row was removed."""
        stmt = select(Invite).where(
            Invite.id == invite_id,
            Invite.is_used.is_(False),
        )
        invite = await self._session.scalar(stmt)
        if invite is None:
            return False
        await self._session.delete(invite)
        await self._session.flush()
        return True

    async def redeem(self, *, token: str, user_id: int) -> bool:
        """Marks an unused invite as redeemed by `user_id`.

        Returns:
            True if the token existed and was unused; False otherwise.
        """
        stmt = select(Invite).where(
            Invite.token == token,
            Invite.is_used.is_(False),
        )
        invite = await self._session.scalar(stmt)
        if invite is None:
            return False
        invite.is_used = True
        invite.used_by_user_id = user_id
        invite.used_at = datetime.now(tz=UTC)
        await self._session.flush()
        return True
