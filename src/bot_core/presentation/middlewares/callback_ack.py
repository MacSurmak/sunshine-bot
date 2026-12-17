"""Unified instant callback acknowledgement middleware for all inline buttons.

Responsibility:
    Answers every authorized, non-throttled `CallbackQuery` IMMEDIATELY BEFORE
    invoking the downstream handler so Telegram inline buttons never appear frozen
    during long-running async work (LLM calls, weather API lookups, DB queries).

Invariants:
    - Registered on `dp.callback_query.middleware(...)` (inner middleware), so
      `AuthMiddleware` and `ThrottlingMiddleware` on `dp.update.outer_middleware`
      still execute first and can display `show_alert=True` popups when blocking.
    - Swallows `TelegramBadRequest` on `event.answer()` (e.g. expired query IDs)
      without aborting handler execution.

Dependencies:
    collections.abc, aiogram, loguru, bot_core.presentation.middlewares.db.

Extension Point:
    Zero per-handler boilerplate required; all feature routers inherit this globally.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery, TelegramObject
from loguru import logger

from bot_core.presentation.middlewares.db import HandlerResult, MiddlewareData


class InstantCallbackAckMiddleware(BaseMiddleware):
    """Acknowledges every incoming CallbackQuery before running its handler."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, MiddlewareData], Awaitable[HandlerResult]],
        event: TelegramObject,
        data: MiddlewareData,
    ) -> HandlerResult:
        """Calls `event.answer()` immediately, then awaits the handler."""
        if isinstance(event, CallbackQuery):
            try:
                await event.answer()
            except TelegramBadRequest as exc:
                logger.debug("Instant callback ack skipped: {}", exc)
        return await handler(event, data)
