"""Multilingual Telegram BotCommand menu registration (global and per-chat).

Responsibility:
    Registers only `/start` in the native Telegram menu; all user and admin
    interactions happen via inline buttons or natural-language chat with the LLM.

Invariants:
    - Strictly `/start` only — zero other slash commands.
    - Command descriptions come strictly from `LexiconSchema`.
"""

from __future__ import annotations

from aiogram import Bot
from aiogram.types import BotCommand, BotCommandScopeChat

from bot_core.lexicon.loader import LexiconRegistry


def _build_commands(
    lexicon: LexiconRegistry,
    *,
    lang: str,
    is_admin: bool,
) -> list[BotCommand]:
    """Builds the minimal BotCommand list containing only `/start`."""
    _ = is_admin
    common = lexicon.get(lang).common
    return [
        BotCommand(command="start", description=common.cmd_start_desc),
    ]


async def set_bot_commands(bot: Bot, lexicon: LexiconRegistry) -> None:
    """Registers global localized `/start` command for every supported language."""
    for lang in lexicon.supported_languages:
        await bot.set_my_commands(
            commands=_build_commands(lexicon, lang=lang, is_admin=False),
            language_code=lang,
        )

    await bot.set_my_commands(
        commands=_build_commands(
            lexicon,
            lang=lexicon.default_language,
            is_admin=False,
        )
    )


async def sync_user_commands(
    bot: Bot,
    lexicon: LexiconRegistry,
    *,
    chat_id: int,
    lang: str,
    is_admin: bool,
) -> None:
    """Synchronizes the native Telegram `≡` menu for a specific user chat (`/start` only)."""
    await bot.set_my_commands(
        commands=_build_commands(lexicon, lang=lang, is_admin=is_admin),
        scope=BotCommandScopeChat(chat_id=chat_id),
    )
