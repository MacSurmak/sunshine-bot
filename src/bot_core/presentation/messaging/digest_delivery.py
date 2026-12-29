"""Presentation-layer Telegram delivery adapter for `DigestService`.

Responsibility:
    Implements `DigestDeliveryPort` using `ScreenManager` and `sunshine_kb`
    keyboard builders so `application/digest_service.py` stays completely decoupled
    from `bot_core.presentation.*`.

Invariants:
    - Never deletes messages; delegates all sends to `ScreenManager`.
    - Chooses reaction vs plain keyboard based solely on `has_word` and `is_admin`.

Dependencies:
    aiogram, bot_core.application.digest_trace,
    bot_core.presentation.keyboards.sunshine_kb,
    bot_core.presentation.messaging.screen_manager.

Extension Point:
    Add new digest delivery channels (e.g. printable postcard queue or webhook
    mirror) by wrapping or composing `DigestDeliveryPort` implementations.
"""

from __future__ import annotations

from aiogram.types import InputRichMessage

from bot_core.application.digest_trace import TraceSnapshot, format_admin_trace_html
from bot_core.presentation.keyboards.sunshine_kb import (
    digest_reaction_kb,
    plain_digest_kb,
    test_digest_result_kb,
)
from bot_core.presentation.messaging.screen_manager import ScreenManager


class TelegramDigestDelivery:
    """Delivers production digests, dry-run tests, and admin traces via `ScreenManager`."""

    def __init__(self, screen_manager: ScreenManager) -> None:
        self._screen_manager = screen_manager

    async def send_prod_digest(
        self,
        *,
        chat_id: int,
        lang: str,
        digest_id: int,
        rich_message: InputRichMessage,
        has_word: bool,
        is_admin: bool,
    ) -> int | None:
        """Sends a production Rich Message digest with appropriate inline keyboard."""
        l10n = self._screen_manager.lexicon_for(lang)
        reply_markup = (
            digest_reaction_kb(
                l10n,
                digest_id=digest_id,
                is_admin=is_admin,
            )
            if has_word
            else plain_digest_kb(l10n, is_admin=is_admin)
        )
        sent = await self._screen_manager.send_rich_notice(
            chat_id=chat_id,
            rich_message=rich_message,
            reply_markup=reply_markup,
        )
        return sent.message_id if sent is not None else None

    async def send_test_digest(
        self,
        *,
        chat_id: int,
        lang: str,
        rich_message: InputRichMessage,
    ) -> None:
        """Sends a dry-run admin test Rich Message digest with return-to-menu keyboard."""
        l10n = self._screen_manager.lexicon_for(lang)
        await self._screen_manager.send_rich_notice(
            chat_id=chat_id,
            rich_message=rich_message,
            reply_markup=test_digest_result_kb(l10n),
        )

    async def send_admin_trace(
        self,
        *,
        chat_id: int,
        lang: str,
        slot_label: str,
        is_test: bool,
        base_word: str,
        display_word: str,
        word_source: str,
        trace: TraceSnapshot,
        slot_time_label: str,
    ) -> None:
        """Formats and sends the diagnostic execution trace to an admin chat."""
        l10n = self._screen_manager.lexicon_for(lang)
        trace_html = format_admin_trace_html(
            l10n=l10n,
            slot_label=slot_label,
            is_test=is_test,
            base_word=base_word,
            display_word=display_word,
            word_source=word_source,
            trace=trace,
            slot_time_label=slot_time_label,
        )
        await self._screen_manager.send_notice(
            chat_id=chat_id,
            text=trace_html,
        )
