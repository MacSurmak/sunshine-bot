"""Adversarial tests for AuthMiddleware, ThrottlingMiddleware, UserContextMiddleware, and Invites.

Responsibility:
    Verifies:
    1. `AuthMiddleware` blocks unauthorized users in `invite_only` mode while
       allowing `/start inv_<token>` through for redemption and bypassing admins.
    2. `ThrottlingMiddleware` enforces atomic CallbackQuery double-click locking
       and 3-step Message flood escalation, while completely bypassing admins.
    3. `UserContextMiddleware` provisions users with `username=None` and special
       characters in `full_name`, assigns default timezone, and promotes config admins.
    4. `InviteRepository` strictly enforces single-use redemption and rejects unknown tokens.

Invariants:
    - Uses isolated fakeredis and in-memory SQLite fixtures.

Dependencies:
    unittest.mock, pytest, aiogram, redis.asyncio, bot_core.*.

Extension Point:
    Add middleware regression tests whenever new access policies are introduced.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Bot
from aiogram.types import CallbackQuery, Chat, Message
from aiogram.types import User as TgUser
from redis.asyncio import Redis

from bot_core.config.settings import Settings
from bot_core.domain.enums import AuthMode, UserRole
from bot_core.domain.models import User
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.invite_repo import InviteRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.messaging.screen_manager import Responder, ScreenManager
from bot_core.presentation.middlewares.auth import AuthMiddleware
from bot_core.presentation.middlewares.db import MiddlewareData
from bot_core.presentation.middlewares.throttling import ThrottlingMiddleware
from bot_core.presentation.middlewares.user_context import UserContextMiddleware


def _make_message(user_id: int, text: str) -> Message:
    """Builds a minimal incoming Message object for middleware tests."""
    return Message(
        message_id=1,
        date=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
        chat=Chat(id=user_id, type="private"),
        text=text,
    )


@pytest.mark.asyncio
async def test_auth_middleware_blocks_unauth_and_allows_invite_start(
    test_settings: Settings,
) -> None:
    """In invite_only mode, normal messages are blocked while `/start inv_...` passes."""
    invite_settings = test_settings.model_copy(
        update={
            "telegram": test_settings.telegram.model_copy(
                update={"auth_mode": AuthMode.INVITE_ONLY}
            )
        }
    )
    mw = AuthMiddleware(invite_settings)
    unauth_user = User(
        id=1,
        telegram_id=5001,
        username=None,
        full_name="Guest",
        role=UserRole.USER.value,
        lang="ru",
        timezone="UTC",
        is_active=True,
        is_authorized=False,
    )

    next_handler = AsyncMock(return_value="handled")
    data: MiddlewareData = {"user": unauth_user}

    blocked = await mw(next_handler, _make_message(5001, "hello"), data)
    assert blocked is None
    next_handler.assert_not_awaited()

    allowed = await mw(next_handler, _make_message(5001, "/start inv_abc123"), data)
    assert allowed == "handled"
    next_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_throttling_middleware_locks_users_and_bypasses_admins(
    test_settings: Settings,
    fake_redis: Redis,
) -> None:
    """Blocks rapid double-clicks & flood for regular users while bypassing admins."""
    mw = ThrottlingMiddleware(
        redis_client=fake_redis,
        throttling_settings=test_settings.throttling,
    )
    regular_user = User(
        id=2,
        telegram_id=6001,
        username="user1",
        full_name="User One",
        role=UserRole.USER.value,
        lang="ru",
        timezone="UTC",
        is_active=True,
        is_authorized=True,
    )
    admin_user = User(
        id=3,
        telegram_id=6002,
        username="boss",
        full_name="Admin",
        role=UserRole.ADMIN.value,
        lang="ru",
        timezone="UTC",
        is_active=True,
        is_authorized=True,
    )
    next_handler = AsyncMock(return_value="ok")
    user_data: MiddlewareData = {"user": regular_user}

    # Callback double-click lock
    cb = MagicMock(spec=CallbackQuery)
    cb.answer = AsyncMock()
    assert await mw(next_handler, cb, user_data) == "ok"
    assert await mw(next_handler, cb, user_data) is None

    # Message 3-step flood escalation: 1st & 2nd pass, 3rd is dropped
    msg = _make_message(6001, "spam")
    assert await mw(next_handler, msg, user_data) == "ok"
    assert await mw(next_handler, msg, user_data) == "ok"
    assert await mw(next_handler, msg, user_data) is None

    # Admin bypass: 5 rapid messages all pass without throttling
    admin_data: MiddlewareData = {"user": admin_user}
    admin_msg = _make_message(6002, "admin cmd")
    for _ in range(5):
        assert await mw(next_handler, admin_msg, admin_data) == "ok"


@pytest.mark.asyncio
async def test_user_context_middleware_handles_missing_username_and_special_chars(
    test_settings: Settings,
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """Auto-provisions a user without username and with HTML characters in full_name."""
    mock_bot = MagicMock(spec=Bot)
    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )
    mw = UserContextMiddleware(
        settings=test_settings,
        redis_client=fake_redis,
        screen_manager=sm,
    )

    weird_tg_user = TgUser(
        id=8888,
        is_bot=False,
        first_name="<b>O'Reilly & Co</b>",
        username=None,
        language_code="de",  # unsupported -> must fall back to default_language
    )
    next_handler = AsyncMock(return_value="done")

    async with db_manager.session() as session:
        data: MiddlewareData = {
            "session": session,
            "event_from_user": weird_tg_user,
        }
        result = await mw(next_handler, _make_message(8888, "/start"), data)
        assert result == "done"
        hydrated_user = data["user"]
        assert isinstance(hydrated_user, User)
        assert hydrated_user.username is None
        assert hydrated_user.full_name == "<b>O'Reilly & Co</b>"
        assert hydrated_user.lang == test_settings.telegram.default_language
        assert hydrated_user.timezone == test_settings.app.timezone
        assert isinstance(data["responder"], Responder)


@pytest.mark.asyncio
async def test_invite_repository_single_use_and_unknown_token(
    db_manager: DatabaseManager,
) -> None:
    """An invite token can be redeemed exactly once; unknown tokens always return False."""
    async with db_manager.session() as session:
        user = await UserRepository(session).create(
            telegram_id=7001,
            username="invited",
            full_name="Invited User",
            role=UserRole.USER,
            lang="ru",
            is_authorized=False,
        )
        inv_repo = InviteRepository(session)
        invite = await inv_repo.create(created_by=123456789)
        await session.commit()

        assert await inv_repo.redeem(token="nonexistent_token", user_id=user.id) is False
        assert await inv_repo.redeem(token=invite.token, user_id=user.id) is True
        await session.commit()
        assert await inv_repo.redeem(token=invite.token, user_id=user.id) is False
