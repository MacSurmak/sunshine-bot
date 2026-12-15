"""Bot block/unblock tracker via `my_chat_member` updates.

Responsibility:
    Listens to Telegram `ChatMemberUpdated` events in private chats and immediately
    updates `users.is_active` (`False` when kicked/blocked, `True` when unblocked),
    keeping broadcast and cron target lists accurate without hitting Forbidden errors.

Invariants:
    - Uses the injected `session` from `DbSessionMiddleware`.

Dependencies:
    aiogram, loguru, sqlalchemy, bot_core.infrastructure.db.repos.user_repo.

Extension Point:
    Extend to handle group/channel membership changes if your bot operates in groups.
"""

from __future__ import annotations

from typing import Final

from aiogram import F, Router
from aiogram.filters import KICKED, MEMBER, ChatMemberUpdatedFilter
from aiogram.types import ChatMemberUpdated
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.infrastructure.db.repos.user_repo import UserRepository

router: Final[Router] = Router(name="chat_member")


@router.my_chat_member(
    F.chat.type == "private",
    ChatMemberUpdatedFilter(member_status_changed=KICKED),
)
async def on_bot_blocked(
    event: ChatMemberUpdated,
    session: AsyncSession,
) -> None:
    """Marks the user inactive immediately when they block the bot."""
    repo = UserRepository(session)
    await repo.set_active(event.from_user.id, is_active=False)
    await session.commit()
    logger.info("User {} blocked the bot; marked is_active=False", event.from_user.id)


@router.my_chat_member(
    F.chat.type == "private",
    ChatMemberUpdatedFilter(member_status_changed=MEMBER),
)
async def on_bot_unblocked(
    event: ChatMemberUpdated,
    session: AsyncSession,
) -> None:
    """Restores `is_active=True` when a previously blocked user restarts the bot."""
    repo = UserRepository(session)
    await repo.set_active(event.from_user.id, is_active=True)
    await session.commit()
    logger.info("User {} unblocked the bot; marked is_active=True", event.from_user.id)
