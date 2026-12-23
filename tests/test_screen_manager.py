"""Adversarial tests for ScreenManager invariants and HTML-safe message splitter.

Responsibility:
    Verifies all core UI guarantees under realistic failure and concurrency scenarios:
    1. Persisting `ui:screen:{chat_id}` in Redis across calls and across bot restarts.
    2. Serializing concurrent `show_screen` calls via per-chat `asyncio.Lock`.
    3. Retiring prior screens by stripping inline buttons without deleting message content.
    4. Editing in place on `CallbackQuery` (including `message is not modified`).
    5. Retiring both the active screen and a stale clicked callback message.
    6. Flipping `user.is_active = False` in PostgreSQL on `TelegramForbiddenError`.
    7. Failing fast on corrupted non-integer values in Redis (Zero Silent Failures).
    8. Splitting >4096 HTML payloads without breaking nested formatting tags.

Invariants:
    - Uses lightweight async mock Bot calls + fakeredis + in-memory SQLite; zero network calls.

Dependencies:
    asyncio, typing, unittest.mock, pytest, aiogram, redis.asyncio, bot_core.*.

Extension Point:
    Add tests for media screens once extended in `ScreenManager`.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.methods import EditMessageReplyMarkup, EditMessageText, SendMessage
from aiogram.types import (
    CallbackQuery,
    Chat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputRichBlockDivider,
    InputRichMessage,
    Message,
)
from redis.asyncio import Redis

from bot_core.domain.enums import UserRole
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.redis.client import RedisKeys
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.messaging.screen_manager import ScreenManager
from bot_core.presentation.messaging.splitter import split_html_text

_MSG_ID_FIRST: Final[int] = 10
_MSG_ID_SECOND: Final[int] = 20
_MSG_ID_FRESH: Final[int] = 77
_MSG_ID_CLEAN: Final[int] = 300
_EXPECTED_STRIP_BOTH: Final[int] = 2
_MIN_SPLIT_CHUNKS: Final[int] = 2


def _make_sent_message(chat_id: int, message_id: int) -> Message:
    """Constructs a minimal aiogram Message instance for mock Bot returns."""
    return Message(
        message_id=message_id,
        date=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
        chat=Chat(id=chat_id, type="private"),
        text="ok",
    )


class _SequentialSlowSender:
    """Async send_message double with monotonic IDs and artificial latency."""

    def __init__(self, start_id: int) -> None:
        """Initializes message ID sequence without nonlocal."""
        self._counter = start_id

    async def send(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> Message:
        """Sleeps briefly then returns the next sequential Message."""
        _ = (text, reply_markup)
        await asyncio.sleep(0.02)
        self._counter += 1
        return _make_sent_message(chat_id, self._counter)


@pytest.mark.asyncio
async def test_screen_manager_persists_in_redis_across_restart(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """A fresh ScreenManager instance (simulating restart) retires the prior Redis screen ID."""
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(
        side_effect=[
            _make_sent_message(1001, _MSG_ID_FIRST),
            _make_sent_message(1001, _MSG_ID_SECOND),
        ]
    )
    mock_bot.delete_message = AsyncMock(return_value=True)
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)

    sm_before_restart = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )
    first = await sm_before_restart.show_screen(chat_id=1001, text="Screen 1", force_new=True)
    assert first is not None
    assert first.message_id == _MSG_ID_FIRST
    assert await fake_redis.get(RedisKeys.active_screen(1001)) == f"{_MSG_ID_FIRST}:e"

    sm_after_restart = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )
    second = await sm_after_restart.show_screen(chat_id=1001, text="Screen 2", force_new=True)
    assert second is not None
    assert second.message_id == _MSG_ID_SECOND
    mock_bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=1001,
        message_id=_MSG_ID_FIRST,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()
    assert await fake_redis.get(RedisKeys.active_screen(1001)) == f"{_MSG_ID_SECOND}:e"


@pytest.mark.asyncio
async def test_screen_manager_serializes_concurrent_updates_per_chat(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """Two concurrent show_screen calls for the same chat serialize via per-chat lock."""
    sender = _SequentialSlowSender(start_id=100)
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(side_effect=sender.send)
    mock_bot.delete_message = AsyncMock(return_value=True)
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    msg1, msg2 = await asyncio.gather(
        sm.show_screen(chat_id=1010, text="First", force_new=True),
        sm.show_screen(chat_id=1010, text="Second", force_new=True),
    )
    assert msg1 is not None
    assert msg2 is not None
    mock_bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=1010,
        message_id=101,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()
    assert await fake_redis.get(RedisKeys.active_screen(1010)) == "102:e"


@pytest.mark.asyncio
async def test_screen_manager_ignores_not_modified_when_stripping_markup(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """Strips inline keyboard safely without ever calling delete_message."""
    await fake_redis.set(RedisKeys.active_screen(1002), "55")

    mock_bot = MagicMock(spec=Bot)
    mock_bot.delete_message = AsyncMock()
    mock_bot.edit_message_reply_markup = AsyncMock(
        side_effect=TelegramBadRequest(
            method=EditMessageReplyMarkup(chat_id=1002, message_id=55),
            message="Bad Request: message is not modified",
        )
    )
    mock_bot.send_message = AsyncMock(return_value=_make_sent_message(1002, _MSG_ID_FRESH))

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    sent = await sm.show_screen(chat_id=1002, text="Fresh screen", force_new=True)
    assert sent is not None
    assert sent.message_id == _MSG_ID_FRESH
    mock_bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=1002,
        message_id=55,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_screen_manager_edits_in_place_and_ignores_not_modified(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """CallbackQuery edits in place and treats 'message is not modified' as success."""
    await fake_redis.set(RedisKeys.active_screen(1003), "99")

    mock_bot = MagicMock(spec=Bot)
    mock_bot.edit_message_text = AsyncMock(
        side_effect=TelegramBadRequest(
            method=EditMessageText(chat_id=1003, message_id=99, text="Same"),
            message="Bad Request: message is not modified",
        )
    )
    mock_bot.send_message = AsyncMock()
    mock_bot.delete_message = AsyncMock()

    cb = MagicMock(spec=CallbackQuery)
    cb.message = _make_sent_message(1003, 99)

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    result = await sm.show_screen(chat_id=1003, text="Same", source_callback=cb)
    assert result is None
    mock_bot.edit_message_text.assert_awaited_once()
    mock_bot.delete_message.assert_not_awaited()
    mock_bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_screen_manager_retires_both_active_and_stale_callback_screen(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """Clicking a stale inline message retires both the active screen and the stale clicked one."""
    await fake_redis.set(RedisKeys.active_screen(1004), "200")

    mock_bot = MagicMock(spec=Bot)
    mock_bot.delete_message = AsyncMock(return_value=True)
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)
    mock_bot.send_message = AsyncMock(return_value=_make_sent_message(1004, _MSG_ID_CLEAN))

    stale_cb = MagicMock(spec=CallbackQuery)
    stale_cb.message = _make_sent_message(1004, 150)

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    sent = await sm.show_screen(
        chat_id=1004,
        text="Clean fresh screen",
        source_callback=stale_cb,
    )
    assert sent is not None
    assert sent.message_id == _MSG_ID_CLEAN
    assert mock_bot.edit_message_reply_markup.await_count == _EXPECTED_STRIP_BOTH
    mock_bot.delete_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_screen_manager_marks_user_inactive_on_forbidden(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """When user blocks the bot (TelegramForbiddenError), user.is_active becomes False."""
    async with db_manager.session() as session:
        await UserRepository(session).create(
            telegram_id=1005,
            username="blocked_user",
            full_name="Blocked",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(
        side_effect=TelegramForbiddenError(
            method=SendMessage(chat_id=1005, text="Hi"),
            message="Forbidden: bot was blocked by the user",
        )
    )

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    result = await sm.push_screen(chat_id=1005, text="Hi")
    assert result is None

    async with db_manager.session() as session:
        user = await UserRepository(session).get_by_telegram_id(1005)
        assert user is not None
        assert user.is_active is False


@pytest.mark.asyncio
async def test_screen_manager_fails_fast_on_corrupted_redis_screen_id(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """Non-integer garbage in Redis screen key fails fast with ValueError."""
    await fake_redis.set(RedisKeys.active_screen(1006), "not_an_integer")

    mock_bot = MagicMock(spec=Bot)
    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    with pytest.raises(ValueError):
        await sm.show_screen(chat_id=1006, text="Corrupted", force_new=True)


def test_split_html_text_preserves_nested_tags_and_entities() -> None:
    """Splitting long HTML text closes/reopens nested tags and keeps entities intact."""
    payload = "<b><i>" + ("hello &lt;world&gt; " * 25) + "</i></b>"
    chunks = split_html_text(payload, max_len=120)
    assert len(chunks) > _MIN_SPLIT_CHUNKS
    for chunk in chunks:
        assert chunk.startswith("<b><i>")
        assert chunk.endswith("</i></b>")
        assert "&lt;world&gt;" in chunk or "hello" in chunk


@pytest.mark.asyncio
async def test_screen_manager_send_card_is_never_overwritten_and_retires_on_command(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """send_card tracks its keyboard as permanent (:p) so both callbacks and /start strip its buttons."""
    await fake_redis.set(RedisKeys.active_screen(1007), "500:e")
    kb = InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Back", callback_data="menu:main")]]
    )
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(
        side_effect=[
            _make_sent_message(1007, 501),
            _make_sent_message(1007, 502),
            _make_sent_message(1007, 503),
            _make_sent_message(1007, 504),
        ]
    )
    mock_bot.edit_message_text = AsyncMock()
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)
    mock_bot.delete_message = AsyncMock()

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    card_msg = await sm.send_card(
        chat_id=1007,
        text="<b>Погода в Москве</b>",
        reply_markup=kb,
    )
    assert card_msg is not None
    assert card_msg.message_id == 501
    assert await fake_redis.get(RedisKeys.active_screen(1007)) == "501:p"
    mock_bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=1007,
        message_id=500,
        reply_markup=None,
    )

    # 1) Clicking a button on the card strips card buttons and opens menu below (never edits card text)
    cb = MagicMock(spec=CallbackQuery)
    cb.message = _make_sent_message(1007, 501)
    menu_msg = await sm.show_screen(chat_id=1007, text="Меню погоды", reply_markup=kb, source_callback=cb)
    assert menu_msg is not None
    assert menu_msg.message_id == 502
    mock_bot.edit_message_text.assert_not_awaited()
    mock_bot.edit_message_reply_markup.assert_awaited_with(
        chat_id=1007,
        message_id=501,
        reply_markup=None,
    )
    assert await fake_redis.get(RedisKeys.active_screen(1007)) == "502:e"

    # 2) Sending a second card then typing /start (no callback) MUST strip the card's buttons
    card2 = await sm.send_card(chat_id=1007, text="<b>Ноябрьск</b>", reply_markup=kb)
    assert card2 is not None
    assert card2.message_id == 503
    assert await fake_redis.get(RedisKeys.active_screen(1007)) == "503:p"

    start_msg = await sm.show_screen(chat_id=1007, text="Главное меню", reply_markup=kb, force_new=True)
    assert start_msg is not None
    assert start_msg.message_id == 504
    mock_bot.edit_message_reply_markup.assert_awaited_with(
        chat_id=1007,
        message_id=503,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()
    assert await fake_redis.get(RedisKeys.active_screen(1007)) == "504:e"


@pytest.mark.asyncio
async def test_screen_manager_edit_message_updates_card_in_place_without_touching_active_screen(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """edit_message updates a card in place without registering it as an editable navigation screen."""
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(return_value=_make_sent_message(1008, 601))
    mock_bot.edit_message_text = AsyncMock(return_value=True)
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)
    mock_bot.delete_message = AsyncMock()

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    await sm.send_card(chat_id=1008, text="<b>Дайджест 1</b>")
    assert await fake_redis.get(RedisKeys.active_screen(1008)) is None

    await sm.edit_message(
        chat_id=1008,
        message_id=601,
        text="<b>Дайджест 1</b>\n\n<i>❤️ Сохранено</i>",
    )
    mock_bot.edit_message_text.assert_awaited_once()
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)
    await sm.edit_reply_markup(chat_id=1008, message_id=601, reply_markup=None)
    mock_bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=1008,
        message_id=601,
        reply_markup=None,
    )
    mock_bot.delete_message.assert_not_awaited()
    assert await fake_redis.get(RedisKeys.active_screen(1008)) is None


@pytest.mark.asyncio
async def test_screen_manager_rich_notice_retires_prior_and_is_retired_by_next_screen(
    db_manager: DatabaseManager,
    fake_redis: Redis,
    test_lexicon: LexiconRegistry,
) -> None:
    """send_rich_notice strips prior screen buttons and registers itself as :p for future retirement."""
    await fake_redis.set(RedisKeys.active_screen(1009), "700:e")
    kb = InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="5", callback_data="dr:1:5")]]
    )
    rich = InputRichMessage(blocks=[InputRichBlockDivider()])

    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_rich_message = AsyncMock(return_value=_make_sent_message(1009, 701))
    mock_bot.send_message = AsyncMock(return_value=_make_sent_message(1009, 702))
    mock_bot.edit_message_reply_markup = AsyncMock(return_value=True)
    mock_bot.delete_message = AsyncMock()

    sm = ScreenManager(
        bot=mock_bot,
        redis_client=fake_redis,
        session_factory=db_manager.session_factory,
        lexicon=test_lexicon,
    )

    sent = await sm.send_rich_notice(chat_id=1009, rich_message=rich, reply_markup=kb)
    assert sent is not None
    assert sent.message_id == 701
    assert await fake_redis.get(RedisKeys.active_screen(1009)) == "701:p"
    mock_bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=1009,
        message_id=700,
        reply_markup=None,
    )

    # Active peer update succeeds when message_id matches active screen
    await sm.edit_reply_markup(
        chat_id=1009,
        message_id=701,
        reply_markup=kb,
        only_if_active=True,
    )
    assert mock_bot.edit_message_reply_markup.await_count == 2

    # Subsequent /start strips the Rich Message's buttons without deleting it
    await sm.show_screen(chat_id=1009, text="Меню", reply_markup=kb, force_new=True)
    mock_bot.edit_message_reply_markup.assert_awaited_with(
        chat_id=1009,
        message_id=701,
        reply_markup=None,
    )
    assert await fake_redis.get(RedisKeys.active_screen(1009)) == "702:e"

    # Late peer update on old digest 701 is skipped because 702 is now active
    prev_calls = mock_bot.edit_message_reply_markup.await_count
    await sm.edit_reply_markup(
        chat_id=1009,
        message_id=701,
        reply_markup=kb,
        only_if_active=True,
    )
    assert mock_bot.edit_message_reply_markup.await_count == prev_calls
    mock_bot.delete_message.assert_not_awaited()
