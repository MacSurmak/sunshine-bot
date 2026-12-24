"""Outer middleware loading User, resolved language, and Responder once per update.

Responsibility:
    Eliminates duplicate `SELECT User` queries across middlewares/filters/handlers by
    loading the `User` once using `data["session"]`, auto-provisioning admins and
    open-mode users (with default IANA timezone from config), updating `last_seen_at`
    with Redis debouncing, and injecting `data["user"]`, `data["lang"]`, and
    `data["responder"]`.

Invariants:
    - Must run strictly AFTER `DbSessionMiddleware` and BEFORE `AuthMiddleware`.
    - Reuses `data["session"]` (never opens a second DB session).
    - Never performs unconditional writes on every update (`last_seen_at` is debounced
      via Redis `SET NX EX`).

Dependencies:
    aiogram, redis.asyncio, sqlalchemy, bot_core.config.settings,
    bot_core.domain.enums, bot_core.domain.models,
    bot_core.infrastructure.db.repos.user_repo,
    bot_core.infrastructure.redis.client,
    bot_core.presentation.messaging.screen_manager.

Extension Point:
    Extend `_resolve_user` if your domain requires eager-loading extra relationships.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject, Update
from aiogram.types import User as TgUser
from loguru import logger
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.chat_coordinator import ChatCoordinator
from bot_core.config.settings import Settings
from bot_core.domain.enums import AuthMode, UserRole
from bot_core.domain.models import User
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.redis.client import RedisKeys
from bot_core.presentation.messaging.screen_manager import Responder, ScreenManager
from bot_core.presentation.middlewares.db import HandlerResult, MiddlewareData


def _describe_event(event: TelegramObject) -> str:
    """Returns a concise, privacy-safe action label for structured INFO logging."""
    inner: TelegramObject = event
    if isinstance(event, Update):
        if isinstance(event.callback_query, CallbackQuery):
            inner = event.callback_query
        elif isinstance(event.message, Message):
            inner = event.message
        else:
            return "update"

    if isinstance(inner, CallbackQuery):
        cb_data = inner.data if inner.data else "-"
        return f"cb {cb_data}"
    if isinstance(inner, Message):
        text = inner.text
        if text is not None:
            stripped = text.strip()
            if stripped.startswith("/"):
                return f"cmd {stripped.split(maxsplit=1)[0]}"
            return f"msg(len={len(stripped)})"
        return "msg(media)"
    return type(inner).__name__


def _chat_id_from_callback(callback: CallbackQuery) -> int:
    """Extracts the target chat_id from a CallbackQuery."""
    if isinstance(callback.message, Message):
        return callback.message.chat.id
    return callback.from_user.id


def _extract_event_context(
    event: TelegramObject,
    data: MiddlewareData,
) -> tuple[TgUser | None, int | None, CallbackQuery | None]:
    """Extracts Telegram user, chat_id, and optional CallbackQuery from an Update."""
    raw_user = data.get("event_from_user")
    tg_user: TgUser | None = raw_user if isinstance(raw_user, TgUser) else None

    callback: CallbackQuery | None = None
    chat_id: int | None = None

    if isinstance(event, Update):
        if isinstance(event.callback_query, CallbackQuery):
            callback = event.callback_query
            chat_id = _chat_id_from_callback(callback)
        elif isinstance(event.message, Message):
            chat_id = event.message.chat.id
        elif tg_user is not None:
            chat_id = tg_user.id
    elif isinstance(event, CallbackQuery):
        callback = event
        chat_id = _chat_id_from_callback(event)
    elif isinstance(event, Message):
        chat_id = event.chat.id
    elif tg_user is not None:
        chat_id = tg_user.id

    return tg_user, chat_id, callback


class UserContextMiddleware(BaseMiddleware):
    """Hydrates `user`, `lang`, and `responder` once per incoming update."""

    def __init__(
        self,
        *,
        settings: Settings,
        redis_client: Redis,
        screen_manager: ScreenManager,
        chat_coordinator: ChatCoordinator | None = None,
    ) -> None:
        """Initializes middleware with Settings, internal Redis client, and ScreenManager."""
        super().__init__()
        self._settings = settings
        self._redis = redis_client
        self._screen_manager = screen_manager
        self._chat_coordinator = chat_coordinator
        self._admin_ids = frozenset(settings.telegram.admin_ids)
        self._supported_langs = frozenset(settings.telegram.supported_languages)

    def _pick_initial_lang(self, tg_user: TgUser) -> str:
        """Selects initial language from Telegram client code if supported."""
        code = tg_user.language_code
        if code is not None and code in self._supported_langs:
            return code
        return self._settings.telegram.default_language

    async def _maybe_touch_last_seen(
        self,
        repo: UserRepository,
        session: AsyncSession,
        telegram_id: int,
    ) -> None:
        """Debounces `last_seen_at` updates via Redis SET NX EX."""
        key = RedisKeys.last_seen_debounce(telegram_id)
        acquired = await self._redis.set(
            key,
            "1",
            nx=True,
            ex=self._settings.redis.last_seen_debounce_sec,
        )
        if acquired:
            await repo.touch_last_seen(telegram_id)
            await session.commit()

    async def __call__(
        self,
        handler: Callable[[TelegramObject, MiddlewareData], Awaitable[HandlerResult]],
        event: TelegramObject,
        data: MiddlewareData,
    ) -> HandlerResult:
        """Loads/provisions User, resolves language, builds Responder, and delegates."""
        raw_session = data.get("session")
        if not isinstance(raw_session, AsyncSession):
            msg = "DbSessionMiddleware must be registered before UserContextMiddleware"
            raise RuntimeError(msg)

        tg_user, chat_id, callback = _extract_event_context(event, data)
        if tg_user is None or tg_user.is_bot:
            return await handler(event, data)

        repo = UserRepository(raw_session)
        db_user: User | None = await repo.get_by_telegram_id(tg_user.id)

        is_config_admin = tg_user.id in self._admin_ids
        if db_user is None:
            initial_lang = self._pick_initial_lang(tg_user)
            is_open = self._settings.telegram.auth_mode == AuthMode.OPEN
            db_user = await repo.create(
                telegram_id=tg_user.id,
                username=tg_user.username,
                full_name=tg_user.full_name,
                role=UserRole.ADMIN if is_config_admin else UserRole.USER,
                lang=initial_lang,
                is_authorized=is_config_admin or is_open,
                timezone=self._settings.app.timezone,
            )
            await raw_session.commit()
            logger.info(
                "New user registered: telegram_id={}, username={}, role={}, authorized={}",
                db_user.telegram_id,
                db_user.username,
                db_user.role,
                db_user.is_authorized,
            )
        else:
            if is_config_admin and (not db_user.is_admin or not db_user.is_authorized):
                db_user.role = UserRole.ADMIN.value
                db_user.is_authorized = True
                await raw_session.commit()
            await self._maybe_touch_last_seen(repo, raw_session, tg_user.id)

        resolved_lang = db_user.lang
        resolved_chat_id = tg_user.id if chat_id is None else chat_id
        responder = Responder(
            screen_manager=self._screen_manager,
            chat_id=resolved_chat_id,
            lang=resolved_lang,
            source_callback=callback,
        )

        data["user"] = db_user
        data["lang"] = resolved_lang
        data["responder"] = responder
        if self._chat_coordinator is not None and (
            isinstance(event, CallbackQuery)
            or (isinstance(event, Message) and event.text is not None and event.text.startswith("/"))
        ):
            self._chat_coordinator.bump_epoch(resolved_chat_id)
        started = time.perf_counter()
        result = await handler(event, data)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "User {} (@{}) -> {} ({:.1f} ms)",
            db_user.telegram_id,
            db_user.username if db_user.username else "-",
            _describe_event(event),
            elapsed_ms,
        )
        return result
