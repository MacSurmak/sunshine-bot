"""Multilingual Telegram BotCommand menu registration (global and per-chat).

Responsibility:
    Registers localized core and sunshine-bot commands globally for each supported
    language at startup, and synchronizes per-chat command menus via
    `BotCommandScopeChat` (exposing `/admin`, `/note`, `/notes`, `/test_digest`
    exclusively to administrators).

Invariants:
    - Command descriptions come strictly from `LexiconSchema`.

Dependencies:
    aiogram, bot_core.lexicon.loader.

Extension Point:
    Add new top-level commands inside `_build_commands` when introducing major features.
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
    """Builds the localized BotCommand list for a user or global scope."""
    bundle = lexicon.get(lang)
    common = bundle.common
    sunshine = bundle.sunshine
    commands = [
        BotCommand(command="start", description=common.cmd_start_desc),
        BotCommand(command="weather", description=sunshine.cmd_weather_desc),
        BotCommand(command="collection", description=sunshine.cmd_collection_desc),
        BotCommand(command="help", description=common.cmd_help_desc),
        BotCommand(command="lang", description=common.cmd_lang_desc),
        BotCommand(command="cancel", description=common.cmd_cancel_desc),
    ]
    if is_admin:
        commands.extend(
            [
                BotCommand(command="note", description=sunshine.cmd_note_desc),
                BotCommand(command="notes", description=sunshine.cmd_notes_desc),
                BotCommand(command="test_digest", description=sunshine.cmd_test_digest_desc),
                BotCommand(command="admin", description=common.cmd_admin_desc),
            ]
        )
    return commands


async def set_bot_commands(bot: Bot, lexicon: LexiconRegistry) -> None:
    """Registers global localized command menus for every supported language."""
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
    """Synchronizes the native Telegram `≡` command menu for a specific user chat."""
    await bot.set_my_commands(
        commands=_build_commands(lexicon, lang=lang, is_admin=is_admin),
        scope=BotCommandScopeChat(chat_id=chat_id),
    )
