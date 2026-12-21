"""Single-active-bottom-screen manager (`ScreenManager`) and per-update `Responder`.

Responsibility:
    Enforces the core UI invariant across every interaction (commands, inline
    button clicks, text/media screens, permanent content cards, fallback inputs,
    and background cron pushes):
    at any moment a chat has AT MOST ONE active interactive navigation screen at
    the bottom of the chat, while message history and content cards are never
    deleted or overwritten.

Invariants:
    - Ephemeral active navigation screen message IDs are persisted in AOF-backed
      internal Redis (`ui:screen:{chat_id}`) as plain integer strings.
    - Per-chat `asyncio.Lock` prevents concurrent updates from spawning duplicate screens.
    - Editing in place is used ONLY when a text-only callback originates from the
      currently active text-only navigation screen (`prev_id is not None` and
      `source_callback.message.message_id == prev_id`).
    - Retiring a prior screen ALWAYS strips its inline keyboard
      (`edit_message_reply_markup(reply_markup=None)`) and NEVER calls `delete_message`.
    - Permanent content cards (`send_card`, `send_rich_notice`) do NOT register as the
      editable navigation screen in Redis, so clicking a button on a card opens the next
      screen below without ever overwriting or deleting the card.
    - `TelegramForbiddenError` automatically marks `users.is_active = False` in PostgreSQL.

Dependencies:
    asyncio, aiogram, loguru, redis.asyncio, sqlalchemy,
    bot_core.infrastructure.db.repos.user_repo, bot_core.infrastructure.redis.client,
    bot_core.lexicon.loader, bot_core.lexicon.schema,
    bot_core.presentation.messaging.splitter.

Extension Point:
    Extend `ScreenManager` with additional media methods (e.g. `video`, `audio`)
    while preserving the same lock + strip-markup + persist Redis sequence.
"""

from __future__ import annotations

import asyncio
from typing import Final

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardMarkup,
    InputFile,
    InputRichMessage,
    Message,
)
from loguru import logger
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.redis.client import RedisKeys
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.messaging.splitter import split_html_text

_NOT_MODIFIED_MARKER: Final[str] = "message is not modified"
_TELEGRAM_CAPTION_LIMIT: Final[int] = 1024


def _is_media_message(msg: Message) -> bool:
    """Returns True when a Telegram Message carries photo/document/video/audio media."""
    return bool(msg.photo or msg.document or msg.video or msg.audio or msg.animation)


def _parse_screen_id(raw: bytes | str | None) -> int | None:
    """Parses `<msg_id>` from Redis, failing fast on corrupted non-integer values."""
    if raw is None:
        return None
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return int(text)


class ScreenManager:
    """Manages the single-active-bottom-screen lifecycle across all chats."""

    def __init__(
        self,
        *,
        bot: Bot,
        redis_client: Redis,
        session_factory: async_sessionmaker[AsyncSession],
        lexicon: LexiconRegistry,
    ) -> None:
        """Initializes ScreenManager with Bot, internal Redis, DB factory, and Lexicon."""
        self._bot = bot
        self._redis = redis_client
        self._session_factory = session_factory
        self._lexicon = lexicon
        self._locks: dict[int, asyncio.Lock] = {}

    def _get_lock(self, chat_id: int) -> asyncio.Lock:
        """Returns the per-chat asyncio.Lock (created lazily)."""
        if chat_id not in self._locks:
            self._locks[chat_id] = asyncio.Lock()
        return self._locks[chat_id]

    async def _mark_inactive(self, telegram_id: int) -> None:
        """Marks a user inactive in PostgreSQL when Telegram returns Forbidden."""
        async with self._session_factory() as session:
            repo = UserRepository(session)
            await repo.set_active(telegram_id, is_active=False)
            await session.commit()

    async def _load_active_screen_id(self, chat_id: int) -> int | None:
        """Reads the active navigation screen message ID from Redis."""
        raw: bytes | str | None = await self._redis.get(RedisKeys.active_screen(chat_id))
        return _parse_screen_id(raw)

    async def _save_active_screen_id(self, chat_id: int, msg_id: int | None) -> None:
        """Persists or clears the active navigation screen message ID in Redis."""
        key = RedisKeys.active_screen(chat_id)
        if msg_id is None:
            await self._redis.delete(key)
            return
        await self._redis.set(key, str(msg_id))

    async def _strip_reply_markup(self, chat_id: int, message_id: int) -> None:
        """Removes inline keyboard buttons while preserving the message content in history."""
        try:
            await self._bot.edit_message_reply_markup(
                chat_id=chat_id,
                message_id=message_id,
                reply_markup=None,
            )
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)
        except TelegramBadRequest as exc:
            logger.debug("Markup strip skipped for {}: {}", message_id, exc)

    async def _retire_previous(self, chat_id: int, previous_msg_id: int | None) -> None:
        """Retires a prior interactive message by stripping its inline keyboard."""
        if previous_msg_id is None:
            return
        await self._strip_reply_markup(chat_id, previous_msg_id)

    async def _safe_send(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None,
    ) -> Message | None:
        """Sends a text message with HTML-safe splitting and RetryAfter / Forbidden handling."""
        chunks = split_html_text(text)
        last_sent: Message | None = None
        for idx, chunk in enumerate(chunks):
            chunk_markup = reply_markup if idx == len(chunks) - 1 else None
            last_sent = await self._send_chunk(
                chat_id=chat_id,
                text=chunk,
                reply_markup=chunk_markup,
            )
            if last_sent is None:
                return None
        return last_sent

    async def _send_chunk(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None,
    ) -> Message | None:
        """Sends a single text chunk with one RetryAfter backoff attempt."""
        try:
            return await self._bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_markup=reply_markup,
            )
        except TelegramRetryAfter as exc:
            await asyncio.sleep(exc.retry_after)
            return await self._bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_markup=reply_markup,
            )
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)
            return None

    async def _send_media_once(
        self,
        *,
        chat_id: int,
        photo: str | InputFile | None,
        document: str | InputFile | None,
        caption: str | None,
        reply_markup: InlineKeyboardMarkup | None,
    ) -> Message | None:
        """Sends a photo or document with RetryAfter backoff and Forbidden handling."""
        try:
            if photo is not None:
                return await self._bot.send_photo(
                    chat_id=chat_id,
                    photo=photo,
                    caption=caption,
                    reply_markup=reply_markup,
                )
            if document is not None:
                return await self._bot.send_document(
                    chat_id=chat_id,
                    document=document,
                    caption=caption,
                    reply_markup=reply_markup,
                )
        except TelegramRetryAfter as exc:
            await asyncio.sleep(exc.retry_after)
            if photo is not None:
                return await self._bot.send_photo(
                    chat_id=chat_id,
                    photo=photo,
                    caption=caption,
                    reply_markup=reply_markup,
                )
            if document is not None:
                return await self._bot.send_document(
                    chat_id=chat_id,
                    document=document,
                    caption=caption,
                    reply_markup=reply_markup,
                )
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)
            return None
        return None

    async def _safe_send_media(
        self,
        *,
        chat_id: int,
        text: str,
        photo: str | InputFile | None,
        document: str | InputFile | None,
        reply_markup: InlineKeyboardMarkup | None,
    ) -> Message | None:
        """Sends photo/document screen, overflowing >1024-char text into follow-up chunks."""
        if len(text) <= _TELEGRAM_CAPTION_LIMIT:
            return await self._send_media_once(
                chat_id=chat_id,
                photo=photo,
                document=document,
                caption=text if text else None,
                reply_markup=reply_markup,
            )
        media_msg = await self._send_media_once(
            chat_id=chat_id,
            photo=photo,
            document=document,
            caption=None,
            reply_markup=None,
        )
        if media_msg is None:
            return None
        return await self._safe_send(
            chat_id=chat_id,
            text=text,
            reply_markup=reply_markup,
        )

    async def _try_edit_in_place(
        self,
        *,
        chat_id: int,
        message_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None,
    ) -> bool:
        """Attempts to edit an existing text screen in place; returns True on success."""
        if len(split_html_text(text)) > 1:
            return False
        try:
            await self._bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                reply_markup=reply_markup,
            )
        except TelegramBadRequest as exc:
            if _NOT_MODIFIED_MARKER in str(exc).lower():
                return True
            logger.debug("In-place edit failed for {} ({}), will recreate", message_id, exc)
            return False
        except TelegramRetryAfter as exc:
            await asyncio.sleep(exc.retry_after)
            await self._bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                reply_markup=reply_markup,
            )
            return True
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)
            return True
        return True

    async def _send_payload(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None,
        photo: str | InputFile | None,
        document: str | InputFile | None,
    ) -> Message | None:
        """Dispatches either a text or media payload to Telegram."""
        if photo is not None or document is not None:
            return await self._safe_send_media(
                chat_id=chat_id,
                text=text,
                photo=photo,
                document=document,
                reply_markup=reply_markup,
            )
        return await self._safe_send(
            chat_id=chat_id,
            text=text,
            reply_markup=reply_markup,
        )

    async def show_screen(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        source_callback: CallbackQuery | None = None,
        force_new: bool = False,
        photo: str | InputFile | None = None,
        document: str | InputFile | None = None,
        keep_source_markup: bool = False,
    ) -> Message | None:
        """Renders the single active interactive navigation screen for `chat_id`."""
        if photo is not None and document is not None:
            msg = "Pass either `photo` or `document` to show_screen(), not both"
            raise ValueError(msg)

        has_media = photo is not None or document is not None

        async with self._get_lock(chat_id):
            prev_id = await self._load_active_screen_id(chat_id)

            can_edit = (
                not force_new
                and not has_media
                and prev_id is not None
                and source_callback is not None
                and isinstance(source_callback.message, Message)
                and not _is_media_message(source_callback.message)
                and source_callback.message.message_id == prev_id
            )

            if can_edit and source_callback is not None and isinstance(source_callback.message, Message):
                target_msg_id = source_callback.message.message_id
                edited = await self._try_edit_in_place(
                    chat_id=chat_id,
                    message_id=target_msg_id,
                    text=text,
                    reply_markup=reply_markup,
                )
                if edited:
                    return None

            await self._retire_previous(chat_id, prev_id)
            if (
                not keep_source_markup
                and source_callback is not None
                and isinstance(source_callback.message, Message)
                and source_callback.message.message_id != prev_id
            ):
                await self._retire_previous(chat_id, source_callback.message.message_id)

            sent = await self._send_payload(
                chat_id=chat_id,
                text=text,
                reply_markup=reply_markup,
                photo=photo,
                document=document,
            )
            if sent is not None:
                await self._save_active_screen_id(chat_id, sent.message_id)
            return sent

    async def push_screen(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        photo: str | InputFile | None = None,
        document: str | InputFile | None = None,
    ) -> Message | None:
        """Pushes a background/cron interactive navigation screen, retiring any prior active screen."""
        return await self.show_screen(
            chat_id=chat_id,
            text=text,
            reply_markup=reply_markup,
            force_new=True,
            photo=photo,
            document=document,
        )

    async def send_card(
        self,
        *,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        source_callback: CallbackQuery | None = None,
        photo: str | InputFile | None = None,
        document: str | InputFile | None = None,
        keep_source_markup: bool = False,
    ) -> Message | None:
        """Sends a permanent content card that will never be overwritten by subsequent navigation screens."""
        if photo is not None and document is not None:
            msg = "Pass either `photo` or `document` to send_card(), not both"
            raise ValueError(msg)

        async with self._get_lock(chat_id):
            prev_id = await self._load_active_screen_id(chat_id)
            await self._retire_previous(chat_id, prev_id)
            if (
                not keep_source_markup
                and source_callback is not None
                and isinstance(source_callback.message, Message)
                and source_callback.message.message_id != prev_id
            ):
                await self._retire_previous(chat_id, source_callback.message.message_id)
            await self._save_active_screen_id(chat_id, None)
            return await self._send_payload(
                chat_id=chat_id,
                text=text,
                reply_markup=reply_markup,
                photo=photo,
                document=document,
            )

    async def send_rich_notice(
        self,
        *,
        chat_id: int,
        rich_message: InputRichMessage,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> Message | None:
        """Sends a native Telegram Bot API 10+ Rich Message without legacy fallback."""
        try:
            return await self._bot.send_rich_message(
                chat_id=chat_id,
                rich_message=rich_message,
                reply_markup=reply_markup,
            )
        except TelegramRetryAfter as exc:
            await asyncio.sleep(exc.retry_after)
            return await self._bot.send_rich_message(
                chat_id=chat_id,
                rich_message=rich_message,
                reply_markup=reply_markup,
            )
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)
            return None

    async def send_notice(
        self,
        *,
        chat_id: int,
        text: str,
    ) -> Message | None:
        """Sends a standalone non-interactive notification (no buttons, does not alter active screen)."""
        return await self._safe_send(chat_id=chat_id, text=text, reply_markup=None)

    async def edit_message(
        self,
        *,
        chat_id: int,
        message_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        """Edits a specific plain-text message or card in place."""
        try:
            await self._bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                reply_markup=reply_markup,
            )
        except TelegramBadRequest as exc:
            if _NOT_MODIFIED_MARKER not in str(exc).lower():
                logger.warning(
                    "Message edit failed for chat_id={} message_id={}: {}",
                    chat_id,
                    message_id,
                    exc,
                )
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)

    async def edit_reply_markup(
        self,
        *,
        chat_id: int,
        message_id: int,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        """Updates only the inline keyboard of a message (safe for Bot API 10+ Rich Messages)."""
        try:
            await self._bot.edit_message_reply_markup(
                chat_id=chat_id,
                message_id=message_id,
                reply_markup=reply_markup,
            )
        except TelegramBadRequest as exc:
            if _NOT_MODIFIED_MARKER not in str(exc).lower():
                logger.warning(
                    "Reply markup edit failed for chat_id={} message_id={}: {}",
                    chat_id,
                    message_id,
                    exc,
                )
        except TelegramForbiddenError:
            await self._mark_inactive(chat_id)

    def lexicon_for(self, lang: str | None) -> LexiconSchema:
        """Returns the typed LexiconSchema for an explicit language code."""
        return self._lexicon.get(lang)


class Responder:
    """Per-update presentation helper bound to the current user, language, and event."""

    def __init__(
        self,
        *,
        screen_manager: ScreenManager,
        chat_id: int,
        lang: str,
        source_callback: CallbackQuery | None = None,
    ) -> None:
        """Creates a Responder scoped to a single incoming Telegram update."""
        self._screen_manager = screen_manager
        self._chat_id = chat_id
        self._lang = lang
        self._source_callback = source_callback

    @property
    def lang(self) -> str:
        """Returns the resolved language code for the current user."""
        return self._lang

    @property
    def l10n(self) -> LexiconSchema:
        """Returns the typed LexiconSchema for the current user's language."""
        return self._screen_manager.lexicon_for(self._lang)

    def l10n_for(self, lang: str) -> LexiconSchema:
        """Returns the typed LexiconSchema for an explicitly overridden language."""
        return self._screen_manager.lexicon_for(lang)

    async def show_screen(
        self,
        text: str,
        *,
        reply_markup: InlineKeyboardMarkup | None = None,
        force_new: bool = False,
        photo: str | InputFile | None = None,
        document: str | InputFile | None = None,
        keep_source_markup: bool = False,
    ) -> Message | None:
        """Renders the active navigation screen (text, photo, or document) for the current chat."""
        return await self._screen_manager.show_screen(
            chat_id=self._chat_id,
            text=text,
            reply_markup=reply_markup,
            source_callback=self._source_callback,
            force_new=force_new,
            photo=photo,
            document=document,
            keep_source_markup=keep_source_markup,
        )

    async def send_card(
        self,
        text: str,
        *,
        reply_markup: InlineKeyboardMarkup | None = None,
        photo: str | InputFile | None = None,
        document: str | InputFile | None = None,
        keep_source_markup: bool = False,
    ) -> Message | None:
        """Sends a permanent content card in the current chat without overwriting it later."""
        return await self._screen_manager.send_card(
            chat_id=self._chat_id,
            text=text,
            reply_markup=reply_markup,
            source_callback=self._source_callback,
            photo=photo,
            document=document,
            keep_source_markup=keep_source_markup,
        )

    async def send_to(
        self,
        *,
        chat_id: int,
        text: str,
    ) -> Message | None:
        """Sends a non-interactive notice to another chat (e.g. admin alert or peer notification)."""
        return await self._screen_manager.send_notice(chat_id=chat_id, text=text)

    async def edit_message(
        self,
        *,
        chat_id: int,
        message_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        """Edits a specific plain-text message or card in any chat."""
        await self._screen_manager.edit_message(
            chat_id=chat_id,
            message_id=message_id,
            text=text,
            reply_markup=reply_markup,
        )

    async def edit_reply_markup(
        self,
        *,
        chat_id: int,
        message_id: int,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        """Updates only the inline keyboard of a message without altering Rich Message blocks."""
        await self._screen_manager.edit_reply_markup(
            chat_id=chat_id,
            message_id=message_id,
            reply_markup=reply_markup,
        )
