"""Adversarial regression tests for v1.4 features (bans, search, invites, media screens, copy broadcast, TZ, logging).

Responsibility:
    Verifies all 8 closed gaps with concrete edge-case assertions:
    1. Universal hard ban (`is_banned`) blocks users even in `open` mode while bypassing admins.
    2. Auth-mode-aware admin keyboards hide Invites outside `invite_only` and access toggle in `open`.
    3. `UserRepository.search_users` matches exact ID, `@username` (case-insensitive), and name substring;
       banned users are excluded from `list_active_telegram_ids` and `get_stats().active_users`.
    4. `InviteRepository.list_active` and `revoke` manage unused invites without touching redeemed rows.
    5. `ScreenManager.show_screen` supports `photo` / `document`, retires text<->media transitions,
       overflows >1024-char captions cleanly, and rejects both `photo` and `document` together.
    6. `BroadcastService.run_copy` delivers via `copy_message` with RetryAfter and Forbidden handling.
    7. `configure_logging` silences `aiogram.middlewares` to WARNING.
    8. `UserRepository.set_timezone` persists IANA timezones for `format_user_dt`.

Invariants:
    - Uses isolated in-memory SQLite and fakeredis fixtures; zero network calls.

Dependencies:
    logging, datetime, unittest.mock, pytest, aiogram, redis.asyncio, bot_core.*.

Extension Point:
    Add new admin/media regression cases here when extending core template workflows.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramForbiddenError, TelegramRetryAfter
from aiogram.methods import CopyMessage
from aiogram.types import (
    CallbackQuery,
    Chat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    PhotoSize,
)
from redis.asyncio import Redis

from bot_core.application.broadcast import BroadcastService
from bot_core.config.settings import Settings
from bot_core.domain.enums import AuthMode, UserRole
from bot_core.domain.models import User
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.invite_repo import InviteRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.logging_setup import configure_logging
from bot_core.presentation.keyboards.admin_kb import admin_panel_kb, admin_user_card_kb
from bot_core.presentation.messaging.screen_manager import ScreenManager
from bot_core.presentation.messaging.timefmt import format_user_dt
from bot_core.presentation.middlewares.auth import AuthMiddleware
from bot_core.presentation.middlewares.db import MiddlewareData

_UID_OK: Final[int] = 2001
_UID_RETRY: Final[int] = 2002
_UID_BLOCKED: Final[int] = 2003
_UID_BANNED: Final[int] = 2004
_EXPECTED_SEARCH_PAIR: Final[int] = 2
_LONG_CAPTION_LEN: Final[int] = 1200
_UID_ALICE: Final[int] = 3001
_OVERFLOW_TEXT_MSG_ID: Final[int] = 41


def _sample_msg(chat_id: int, message_id: int, *, with_photo: bool = False) -> Message:
    """Constructs a minimal aiogram Message (optionally carrying a photo)."""
    photo = (
        [PhotoSize(file_id="ph_1", file_unique_id="u1", width=100, height=100)]
        if with_photo
        else None
    )
    return Message(
        message_id=message_id,
        date=datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
        chat=Chat(id=chat_id, type="private"),
        text=None if with_photo else "ok",
        photo=photo,
    )


def _sample_kb() -> InlineKeyboardMarkup:
    """Returns a minimal single-button inline keyboard."""
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="OK", callback_data="mn:main")]]
    )


@pytest.mark.asyncio
async def test_auth_middleware_blocks_banned_user_in_open_mode(
    test_settings: Settings,
) -> None:
    """Universal `is_banned` blocks non-admins even when `auth_mode == OPEN`."""
    open_settings = test_settings.model_copy(
        update={
            "telegram": test_settings.telegram.model_copy(
                update={"auth_mode": AuthMode.OPEN}
            )
        }
    )
    mw = AuthMiddleware(open_settings)
    banned_user = User(
        id=1,
        telegram_id=9100,
        username="spammer",
        full_name="Spammer",
        role=UserRole.USER.value,
        lang="ru",
        timezone="UTC",
        is_active=True,
        is_authorized=True,
        is_banned=True,
    )
    next_handler = AsyncMock(return_value="ok")
    data: MiddlewareData = {"user": banned_user}

    result = await mw(next_handler, _sample_msg(9100, 1), data)
    assert result is None
    next_handler.assert_not_awaited()


def test_admin_keyboards_adapt_to_auth_mode(test_lexicon: LexiconRegistry) -> None:
    """Invites button appears ONLY in `invite_only`; access toggle hidden in `open`."""
    l10n = test_lexicon.get("ru")

    open_buttons = [
        btn.text for row in admin_panel_kb(l10n, auth_mode=AuthMode.OPEN).inline_keyboard for btn in row
    ]
    wl_buttons = [
        btn.text for row in admin_panel_kb(l10n, auth_mode=AuthMode.WHITELIST).inline_keyboard for btn in row
    ]
    inv_buttons = [
        btn.text for row in admin_panel_kb(l10n, auth_mode=AuthMode.INVITE_ONLY).inline_keyboard for btn in row
    ]

    assert l10n.admin.btn_invites not in open_buttons
    assert l10n.admin.btn_invites not in wl_buttons
    assert l10n.admin.btn_invites in inv_buttons

    regular = User(
        id=10,
        telegram_id=777,
        username="alice",
        full_name="Alice",
        role=UserRole.USER.value,
        lang="ru",
        timezone="UTC",
        is_active=True,
        is_authorized=True,
        is_banned=False,
    )
    card_open = [
        btn.text
        for row in admin_user_card_kb(l10n, target=regular, page=1, auth_mode=AuthMode.OPEN).inline_keyboard
        for btn in row
    ]
    card_inv = [
        btn.text
        for row in admin_user_card_kb(l10n, target=regular, page=1, auth_mode=AuthMode.INVITE_ONLY).inline_keyboard
        for btn in row
    ]
    assert l10n.admin.btn_ban in card_open
    assert l10n.admin.btn_revoke_access not in card_open
    assert l10n.admin.btn_ban in card_inv
    assert l10n.admin.btn_revoke_access in card_inv


@pytest.mark.asyncio
async def test_user_repo_search_ban_stats_and_timezone(
    db_manager: DatabaseManager,
) -> None:
    """Verifies user search (ID/@username/name), ban exclusion from broadcasts, and TZ update."""
    async with db_manager.session() as session:
        repo = UserRepository(session)
        await repo.create(
            telegram_id=3001,
            username="AliceDev",
            full_name="Alice Smith",
            role=UserRole.USER,
            lang="en",
            is_authorized=True,
        )
        await repo.create(
            telegram_id=3002,
            username="bob_ops",
            full_name="Bob Smith",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await repo.set_banned(3002, is_banned=True)
        await repo.set_timezone(3001, "America/Los_Angeles")
        await session.commit()

        by_id = await repo.search_users("3001")
        assert len(by_id) == 1
        assert by_id[0].telegram_id == _UID_ALICE

        by_handle = await repo.search_users("@alicedev")
        assert len(by_handle) == 1
        assert by_handle[0].telegram_id == _UID_ALICE

        by_name = await repo.search_users("Smith")
        assert len(by_name) == _EXPECTED_SEARCH_PAIR

        active_ids = await repo.list_active_telegram_ids()
        assert active_ids == [3001]

        stats = await repo.get_stats()
        assert stats.total_users == _EXPECTED_SEARCH_PAIR
        assert stats.active_users == 1

        alice = await repo.get_by_telegram_id(3001)
        assert alice is not None
        assert alice.timezone == "America/Los_Angeles"
        formatted = format_user_dt(datetime(2026, 12, 15, 20, 0, tzinfo=UTC), user_timezone=alice.timezone)
        assert formatted == "2026-12-15 12:00"


@pytest.mark.asyncio
async def test_invite_repo_list_active_and_revoke(
    db_manager: DatabaseManager,
) -> None:
    """Verifies listing unused invites and revoking an unused invite."""
    async with db_manager.session() as session:
        user_repo = UserRepository(session)
        user = await user_repo.create(
            telegram_id=4001,
            username="inv_user",
            full_name="Invited",
            role=UserRole.USER,
            lang="en",
            is_authorized=False,
        )
        inv_repo = InviteRepository(session)
        inv1 = await inv_repo.create(created_by=100)
        inv2 = await inv_repo.create(created_by=100)
        assert await inv_repo.redeem(token=inv1.token, user_id=user.id) is True
        await session.commit()

        active = await inv_repo.list_active()
        assert [i.id for i in active] == [inv2.id]

        assert await inv_repo.revoke(inv1.id) is False
        assert await inv_repo.revoke(inv2.id) is True
        await session.commit()
        assert await inv_repo.list_active() == []


@pytest.mark.asyncio
async def test_screen_manager_media_transitions_and_caption_overflow(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies photo screens, media->text retirement, >1024 caption overflow, and invalid dual media."""
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(
        side_effect=[_sample_msg(500, 10), _sample_msg(500, 30), _sample_msg(500, 41)]
    )
    mock_bot.send_photo = AsyncMock(
        side_effect=[_sample_msg(500, 20, with_photo=True), _sample_msg(500, 40, with_photo=True)]
    )
    mock_bot.delete_message = AsyncMock()
    mock_bot.edit_message_reply_markup = AsyncMock()
    mock_bot.edit_message_text = AsyncMock()

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    with pytest.raises(ValueError, match="not both"):
        await sm.show_screen(chat_id=500, text="x", photo="p1", document="d1")

    # 1. Text screen -> msg 10
    await sm.show_screen(chat_id=500, text="Initial", reply_markup=_sample_kb())
    # 2. Photo screen -> strips markup on msg 10 without deleting it, sends photo msg 20
    await sm.show_screen(chat_id=500, text="Caption", photo="file_photo_1", reply_markup=_sample_kb())
    mock_bot.edit_message_reply_markup.assert_awaited_with(
        chat_id=500,
        message_id=10,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()
    mock_bot.send_photo.assert_awaited()

    # 3. Callback on photo msg 20 switching back to text -> strips markup on photo 20 (no edit_message_text!)
    cb = MagicMock(spec=CallbackQuery)
    cb.message = _sample_msg(500, 20, with_photo=True)
    await sm.show_screen(chat_id=500, text="Back to text", reply_markup=_sample_kb(), source_callback=cb)
    mock_bot.edit_message_text.assert_not_awaited()
    mock_bot.edit_message_reply_markup.assert_awaited_with(
        chat_id=500,
        message_id=20,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()

    # 4. Photo with caption > 1024 chars -> sends photo without caption + text message 41 with markup
    long_text = "A" * _LONG_CAPTION_LEN
    sent = await sm.show_screen(chat_id=500, text=long_text, photo="file_photo_2", reply_markup=_sample_kb())
    assert sent is not None
    assert sent.message_id == _OVERFLOW_TEXT_MSG_ID


@pytest.mark.asyncio
async def test_broadcast_service_run_copy_handles_retry_forbidden_and_bans(
    db_manager: DatabaseManager,
) -> None:
    """Verifies `BroadcastService.run_copy` skips banned users, retries RetryAfter, and marks Forbidden."""
    async with db_manager.session() as session:
        repo = UserRepository(session)
        for uid in (_UID_OK, _UID_RETRY, _UID_BLOCKED, _UID_BANNED):
            await repo.create(
                telegram_id=uid,
                username=f"u{uid}",
                full_name=f"User {uid}",
                role=UserRole.USER,
                lang="en",
                is_authorized=True,
            )
        await repo.set_banned(_UID_BANNED, is_banned=True)
        await session.commit()

    retried = {"done": False}

    async def fake_copy(*, chat_id: int, from_chat_id: int, message_id: int) -> None:
        _ = (from_chat_id, message_id)
        if chat_id == _UID_RETRY and not retried["done"]:
            retried["done"] = True
            raise TelegramRetryAfter(
                method=CopyMessage(chat_id=chat_id, from_chat_id=1, message_id=1),
                message="Too Many Requests",
                retry_after=0,
            )
        if chat_id == _UID_BLOCKED:
            raise TelegramForbiddenError(
                method=CopyMessage(chat_id=chat_id, from_chat_id=1, message_id=1),
                message="Forbidden: bot was blocked by the user",
            )

    mock_bot = MagicMock(spec=Bot)
    mock_bot.copy_message = AsyncMock(side_effect=fake_copy)

    service = BroadcastService(bot=mock_bot, session_factory=db_manager.session_factory)
    report = await service.run_copy(from_chat_id=999, message_id=42)
    assert report.sent == _EXPECTED_SEARCH_PAIR
    assert report.blocked == 1
    assert report.failed == 0

    async with db_manager.session() as session:
        blocked = await UserRepository(session).get_by_telegram_id(_UID_BLOCKED)
        assert blocked is not None
        assert blocked.is_active is False


def test_logging_mutes_aiogram_middlewares() -> None:
    """Verifies `configure_logging` silences noisy `aiogram.middlewares` INFO logs."""
    configure_logging("INFO")
    assert logging.getLogger("aiogram.middlewares").level == logging.WARNING
