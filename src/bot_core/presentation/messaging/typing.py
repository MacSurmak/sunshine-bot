"""Native Telegram typing-action context manager for long-running operations.

Responsibility:
    Exposes a single canonical async context manager (`typing_indicator`) wrapping
    `aiogram.utils.chat_action.ChatActionSender.typing` so handlers and services
    display native Telegram typing status during LLM or external API calls without
    duplicating boilerplate.

Invariants:
    - Always cleans up the background chat-action loop on block exit or exception.

Dependencies:
    collections.abc, contextlib, aiogram, aiogram.utils.chat_action.

Extension Point:
    Add wrappers for other Telegram chat actions (`upload_photo`, `upload_document`)
    here if needed.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from aiogram import Bot
from aiogram.utils.chat_action import ChatActionSender


@asynccontextmanager
async def typing_indicator(*, bot: Bot, chat_id: int) -> AsyncGenerator[None]:
    """Keeps the native Telegram `typing` chat action active while awaiting work."""
    async with ChatActionSender.typing(bot=bot, chat_id=chat_id):
        yield
