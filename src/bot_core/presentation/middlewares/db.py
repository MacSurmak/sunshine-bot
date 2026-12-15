"""Outer middleware injecting one transactional AsyncSession per update.

Responsibility:
    Opens a single SQLAlchemy `AsyncSession` for the lifetime of an incoming
    Telegram update and injects it into `data["session"]`.

Invariants:
    - Registered FIRST in the `dp.update.outer_middleware` chain.
    - Guarantees session cleanup when the update completes or raises.

Dependencies:
    aiogram, sqlalchemy, bot_core.domain.models,
    bot_core.presentation.messaging.screen_manager.

Extension Point:
    Do not embed business queries here; downstream middlewares and handlers
    reuse `data["session"]`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import TelegramObject
from aiogram.types import User as TgUser
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.domain.models import User
from bot_core.presentation.messaging.screen_manager import Responder

type MiddlewareValue = AsyncSession | User | Responder | TgUser | str | int | bool | None
type MiddlewareData = dict[str, MiddlewareValue]
type HandlerResult = str | int | bool | None


class DbSessionMiddleware(BaseMiddleware):
    """Provides a single AsyncSession per incoming update via `data['session']`."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        """Initializes the middleware with the application's async_sessionmaker."""
        super().__init__()
        self._session_factory = session_factory

    async def __call__(
        self,
        handler: Callable[[TelegramObject, MiddlewareData], Awaitable[HandlerResult]],
        event: TelegramObject,
        data: MiddlewareData,
    ) -> HandlerResult:
        """Opens an AsyncSession, injects it into `data`, and delegates to the next step."""
        async with self._session_factory() as session:
            data["session"] = session
            return await handler(event, data)
