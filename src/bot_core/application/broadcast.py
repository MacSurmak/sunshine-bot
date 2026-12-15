"""Rate-limited broadcast service with RetryAfter backoff, media copy, and block detection.

Responsibility:
    Delivers announcements (plain HTML text or arbitrary copied Telegram messages
    including photos, videos, documents, and captions) to all active non-banned
    authorized users while respecting Telegram's ~30 msg/sec global limit,
    honoring `TelegramRetryAfter`, and marking blocked users (`TelegramForbiddenError`)
    as `is_active=False`.

Invariants:
    - Enforces inter-message delay (`_SEND_INTERVAL_SEC`) to stay safely under limits.
    - Never crashes mid-broadcast on single-user delivery failures.

Dependencies:
    asyncio, collections.abc, dataclasses, aiogram, loguru, sqlalchemy,
    bot_core.infrastructure.db.repos.user_repo.

Extension Point:
    Extend with segmented audience queries if domain filters are needed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramForbiddenError, TelegramRetryAfter
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.infrastructure.db.repos.user_repo import UserRepository

_SEND_INTERVAL_SEC: Final[float] = 0.04


@dataclass(frozen=True, slots=True)
class BroadcastReport:
    """Immutable delivery summary returned after a broadcast run."""

    sent: int
    blocked: int
    failed: int


class BroadcastService:
    """Delivers safe, rate-limited broadcasts (text or media copy) to active bot users."""

    def __init__(
        self,
        *,
        bot: Bot,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Initializes the broadcast service with Bot and DB session factory."""
        self._bot = bot
        self._session_factory = session_factory

    async def _deliver_one(
        self,
        chat_id: int,
        sender: Callable[[int], Awaitable[None]],
    ) -> str:
        """Invokes `sender(chat_id)` with single RetryAfter retry; returns outcome code."""
        try:
            await sender(chat_id)
        except TelegramRetryAfter as exc:
            await asyncio.sleep(exc.retry_after)
            try:
                await sender(chat_id)
            except TelegramAPIError as retry_exc:
                logger.warning("Broadcast retry failed for {}: {}", chat_id, retry_exc)
                return "failed"
            return "sent"
        except TelegramForbiddenError:
            return "blocked"
        except TelegramAPIError as exc:
            logger.warning("Broadcast failed for {}: {}", chat_id, exc)
            return "failed"
        return "sent"

    async def _execute_delivery(
        self,
        sender: Callable[[int], Awaitable[None]],
    ) -> BroadcastReport:
        """Iterates over all eligible users, applies rate limiting, and updates blocked flags."""
        async with self._session_factory() as session:
            repo = UserRepository(session)
            target_ids = await repo.list_active_telegram_ids()

        sent = 0
        blocked_ids: list[int] = []
        failed = 0

        for chat_id in target_ids:
            outcome = await self._deliver_one(chat_id, sender)
            if outcome == "sent":
                sent += 1
            elif outcome == "blocked":
                blocked_ids.append(chat_id)
            else:
                failed += 1
            await asyncio.sleep(_SEND_INTERVAL_SEC)

        if blocked_ids:
            async with self._session_factory() as session:
                repo = UserRepository(session)
                for blocked_id in blocked_ids:
                    await repo.set_active(blocked_id, is_active=False)
                await session.commit()

        return BroadcastReport(sent=sent, blocked=len(blocked_ids), failed=failed)

    async def run(self, text: str) -> BroadcastReport:
        """Broadcasts HTML `text` to all active authorized non-banned users."""

        async def _send_text(chat_id: int) -> None:
            await self._bot.send_message(chat_id=chat_id, text=text)

        return await self._execute_delivery(_send_text)

    async def run_copy(self, *, from_chat_id: int, message_id: int) -> BroadcastReport:
        """Broadcasts any message (text, photo, video, document) via `bot.copy_message`."""

        async def _copy(chat_id: int) -> None:
            await self._bot.copy_message(
                chat_id=chat_id,
                from_chat_id=from_chat_id,
                message_id=message_id,
            )

        return await self._execute_delivery(_copy)
