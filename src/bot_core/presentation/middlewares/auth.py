"""Access control outer middleware supporting bans and open / whitelist / invite_only modes.

Responsibility:
    Checks `data["user"]` hydrated by `UserContextMiddleware` against:
    1. Universal hard ban (`user.is_banned`) across ALL auth modes (except admins).
    2. Configured `telegram.auth_mode`:
       - `open`: permits all non-banned users.
       - `whitelist`: permits only admins and users with `is_authorized=True`.
       - `invite_only`: permits admins, authorized users, and `/start inv_<token>`
         deep-link activation messages.

Invariants:
    - Runs AFTER `UserContextMiddleware` (zero extra DB queries or UPSERTs per click).
    - Hard bans are enforced even in `open` mode.
    - Administrators bypass all access restrictions automatically.

Dependencies:
    collections.abc, typing, aiogram, loguru, bot_core.config.settings,
    bot_core.domain.enums, bot_core.domain.models,
    bot_core.presentation.messaging.screen_manager,
    bot_core.presentation.middlewares.db.

Extension Point:
    Extend with subscription/plan checks or role-based feature gates in feature routers.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Final

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject, Update
from loguru import logger

from bot_core.config.settings import Settings
from bot_core.domain.enums import AuthMode
from bot_core.domain.models import User
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.middlewares.db import HandlerResult, MiddlewareData

INVITE_PAYLOAD_PREFIX: Final[str] = "inv_"
_DEEP_LINK_PARTS: Final[int] = 2


def _extract_inner_event(event: TelegramObject) -> Message | CallbackQuery | None:
    """Extracts the concrete Message or CallbackQuery from an Update."""
    if isinstance(event, Update):
        if isinstance(event.message, Message):
            return event.message
        if isinstance(event.callback_query, CallbackQuery):
            return event.callback_query
        return None
    if isinstance(event, Message):
        return event
    if isinstance(event, CallbackQuery):
        return event
    return None


def _is_invite_start(inner: Message | CallbackQuery | None) -> bool:
    """Returns True when the event is a `/start inv_<token>` activation command."""
    if inner is None or not isinstance(inner, Message):
        return False
    text = inner.text
    if text is None:
        return False
    parts = text.strip().split(maxsplit=1)
    return (
        len(parts) == _DEEP_LINK_PARTS
        and parts[0].startswith("/start")
        and parts[1].startswith(INVITE_PAYLOAD_PREFIX)
    )


async def _notify_denied(
    *,
    inner: Message | CallbackQuery | None,
    user: User,
    responder: Responder,
    alert_text: str,
    notice_text: str,
) -> None:
    """Sends a localized denial alert or notice depending on event type."""
    if inner is None:
        return
    if isinstance(inner, CallbackQuery):
        await inner.answer(alert_text, show_alert=True)
    elif isinstance(inner, Message):
        await responder.send_to(chat_id=user.telegram_id, text=notice_text)


class AuthMiddleware(BaseMiddleware):
    """Enforces universal user bans and bot-wide access control policy."""

    def __init__(self, settings: Settings) -> None:
        """Initializes middleware with validated Settings."""
        super().__init__()
        self._auth_mode = settings.telegram.auth_mode

    async def __call__(
        self,
        handler: Callable[[TelegramObject, MiddlewareData], Awaitable[HandlerResult]],
        event: TelegramObject,
        data: MiddlewareData,
    ) -> HandlerResult:
        """Blocks banned users in all modes and enforces whitelist/invite_only policies."""
        raw_user = data.get("user")
        if not isinstance(raw_user, User):
            return await handler(event, data)

        if raw_user.is_admin:
            return await handler(event, data)

        inner = _extract_inner_event(event)
        raw_responder = data.get("responder")
        responder = raw_responder if isinstance(raw_responder, Responder) else None

        if raw_user.is_banned:
            logger.warning(
                "Banned user blocked: telegram_id={}, username={}",
                raw_user.telegram_id,
                raw_user.username,
            )
            if responder is not None:
                await _notify_denied(
                    inner=inner,
                    user=raw_user,
                    responder=responder,
                    alert_text=responder.l10n.errors.user_banned_alert,
                    notice_text=responder.l10n.errors.user_banned,
                )
            return None

        if self._auth_mode == AuthMode.OPEN or raw_user.is_authorized:
            return await handler(event, data)

        if self._auth_mode == AuthMode.INVITE_ONLY and _is_invite_start(inner):
            return await handler(event, data)

        logger.warning(
            "Unauthorized access blocked: telegram_id={}, username={}",
            raw_user.telegram_id,
            raw_user.username,
        )
        if responder is not None:
            await _notify_denied(
                inner=inner,
                user=raw_user,
                responder=responder,
                alert_text=responder.l10n.errors.access_denied_alert,
                notice_text=responder.l10n.errors.access_denied,
            )
        return None
