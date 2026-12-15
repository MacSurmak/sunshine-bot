"""Global aiogram error router with structured logging and debounced admin alerts.

Responsibility:
    Catches unhandled exceptions raised inside handlers, logs full context
    (`update_id`, `user_id`, exception type), notifies the user politely via
    `Responder`, and sends a Redis-debounced alert to configured admins directly
    through `Bot` (so alerts still fire even if `UserContextMiddleware` failed).

Invariants:
    - Admin alerts are debounced by error signature (`err_alert:<ExcType>`) so an
      outage never triggers a Telegram flood ban on the admin chat.
    - Escapes HTML characters in exception details before sending to Telegram.

Dependencies:
    html, aiogram, loguru, redis.asyncio, bot_core.config.settings,
    bot_core.infrastructure.redis.client, bot_core.lexicon.loader,
    bot_core.presentation.messaging.screen_manager.

Extension Point:
    Add specialized error handlers above this catch-all for domain exceptions.
"""

from __future__ import annotations

import html
from typing import Final

from aiogram import Bot, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import ErrorEvent
from loguru import logger
from redis.asyncio import Redis
from redis.exceptions import RedisError

from bot_core.config.settings import Settings
from bot_core.domain.models import User
from bot_core.infrastructure.redis.client import RedisKeys
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.messaging.screen_manager import Responder

router: Final[Router] = Router(name="global_errors")
_MAX_DETAILS_LEN: Final[int] = 400


@router.errors()
async def handle_global_error(
    event: ErrorEvent,
    *,
    bot: Bot,
    settings: Settings,
    lexicon: LexiconRegistry,
    redis_client: Redis,
    user: User | None = None,
    responder: Responder | None = None,
) -> bool:
    """Logs unexpected handler failures, informs the user, and alerts admins with debounce."""
    exc = event.exception
    exc_type = type(exc).__name__
    user_id = user.telegram_id if user is not None else 0

    logger.opt(exception=exc).error(
        "Unhandled error in update {}: user_id={}, type={}",
        event.update.update_id,
        user_id,
        exc_type,
    )

    if responder is not None and user_id > 0:
        await responder.send_to(
            chat_id=user_id,
            text=responder.l10n.errors.unexpected_error,
        )

    should_alert = True
    try:
        debounce_key = RedisKeys.error_alert_debounce(exc_type)
        acquired = await redis_client.set(
            debounce_key,
            "1",
            nx=True,
            ex=settings.redis.error_alert_debounce_sec,
        )
        should_alert = bool(acquired)
    except RedisError as redis_exc:
        logger.warning("Error alert debounce unavailable: {}", redis_exc)

    if should_alert:
        admin_l10n = lexicon.get(settings.telegram.default_language)
        details = html.escape(str(exc)[:_MAX_DETAILS_LEN])
        alert_text = admin_l10n.admin.alert_error_title.format(
            user_id=user_id,
            error_type=html.escape(exc_type),
            details=details,
        )
        for admin_id in settings.telegram.admin_ids:
            try:
                await bot.send_message(chat_id=admin_id, text=alert_text)
            except TelegramAPIError as send_exc:
                logger.warning("Failed to deliver admin error alert to {}: {}", admin_id, send_exc)

    return True
