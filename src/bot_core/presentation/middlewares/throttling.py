"""Dual-layer Redis throttling middleware (CallbackQuery lock + 3-step Message flood guard).

Responsibility:
    Protects handlers from two distinct abuse patterns using the internal Redis sidecar:
    1. `CallbackQuery`: atomic `SET cb_lock:{uid} 1 NX PX <ms>` double-click lock.
    2. `Message`: 3-step escalation (`INCR flood:{uid}` + `EXPIRE`):
       - step 1: allowed;
       - step 2: allowed with extended window;
       - step >= 3: dropped with debounced localized warning.

Invariants:
    - Admins bypass message flood throttling to allow rapid operational commands.
    - Never stores process-local `time.monotonic()` in Redis (pure Redis TTLs only).

Dependencies:
    aiogram, redis.asyncio, bot_core.config.settings, bot_core.domain.models,
    bot_core.infrastructure.redis.client, bot_core.presentation.messaging.screen_manager.

Extension Point:
    Adjust thresholds purely via `config.yaml -> throttling`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Final

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject, Update
from redis.asyncio import Redis

from bot_core.config.settings import ThrottlingSettings
from bot_core.domain.models import User
from bot_core.infrastructure.redis.client import RedisKeys
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.middlewares.db import HandlerResult, MiddlewareData

_ESCALATION_STEP_TWO: Final[int] = 2
_ESCALATION_BLOCK_THRESHOLD: Final[int] = 3


class ThrottlingMiddleware(BaseMiddleware):
    """Atomic Redis rate limiter separating callback double-clicks from message flood."""

    def __init__(
        self,
        *,
        redis_client: Redis,
        throttling_settings: ThrottlingSettings,
    ) -> None:
        """Initializes middleware with the shared internal Redis client and thresholds."""
        super().__init__()
        self._redis = redis_client
        self._cfg = throttling_settings

    async def _handle_callback(
        self,
        callback: CallbackQuery,
        user: User,
        responder: Responder | None,
    ) -> bool:
        """Acquires short atomic double-click lock; returns False if throttled."""
        lock_key = RedisKeys.callback_lock(user.telegram_id)
        acquired = await self._redis.set(
            lock_key,
            "1",
            nx=True,
            px=self._cfg.callback_lock_ms,
        )
        if not acquired:
            if responder is not None:
                await callback.answer(
                    responder.l10n.errors.callback_locked,
                    show_alert=False,
                )
            return False
        return True

    async def _handle_message(
        self,
        user: User,
        responder: Responder | None,
    ) -> bool:
        """Applies 3-step Redis flood escalation; returns False if throttled."""
        if user.is_admin:
            return True

        counter_key = RedisKeys.flood_counter(user.telegram_id)
        hits = int(await self._redis.incr(counter_key))

        if hits == 1:
            await self._redis.expire(counter_key, self._cfg.message_window_sec)
            return True

        if hits == _ESCALATION_STEP_TWO:
            await self._redis.expire(counter_key, self._cfg.message_window_sec)
            return True

        await self._redis.expire(counter_key, self._cfg.message_ban_sec)
        if hits >= _ESCALATION_BLOCK_THRESHOLD and responder is not None:
            warn_key = RedisKeys.flood_warning(user.telegram_id)
            should_warn = await self._redis.set(
                warn_key,
                "1",
                nx=True,
                ex=self._cfg.message_warn_cooldown_sec,
            )
            if should_warn:
                await responder.send_to(
                    chat_id=user.telegram_id,
                    text=responder.l10n.errors.throttling_warning,
                )
        return False

    async def __call__(
        self,
        handler: Callable[[TelegramObject, MiddlewareData], Awaitable[HandlerResult]],
        event: TelegramObject,
        data: MiddlewareData,
    ) -> HandlerResult:
        """Enforces callback lock or message anti-flood before delegating."""
        raw_user = data.get("user")
        if not isinstance(raw_user, User):
            return await handler(event, data)

        raw_responder = data.get("responder")
        responder = raw_responder if isinstance(raw_responder, Responder) else None

        inner_cb: CallbackQuery | None = None
        inner_msg: Message | None = None
        if isinstance(event, Update):
            inner_cb = event.callback_query
            inner_msg = event.message
        elif isinstance(event, CallbackQuery):
            inner_cb = event
        elif isinstance(event, Message):
            inner_msg = event

        if inner_cb is not None:
            allowed = await self._handle_callback(inner_cb, raw_user, responder)
            if not allowed:
                return None
        elif inner_msg is not None:
            allowed = await self._handle_message(raw_user, responder)
            if not allowed:
                return None

        return await handler(event, data)
