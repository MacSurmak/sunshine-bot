"""Multilingual Telegram BotCommand menu registration (global and per-chat).

Responsibility:
    Registers localized `/start`, `/help`, `/lang`, `/cancel` commands globally
    for each supported language at startup, and synchronizes per-chat command
    menus via `BotCommandScopeChat` whenever a user starts the bot or switches
    language (also exposing `/admin` exclusively to administrators).

Invariants:
    - Command descriptions come strictly from `LexiconSchema.common`.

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
    l10n = lexicon.get(lang).common
    commands = [
        BotCommand(command="start", description=l10n.cmd_start_desc),
        BotCommand(command="help", description=l10n.cmd_help_desc),
        BotCommand(command="lang", description=l10n.cmd_lang_desc),
        BotCommand(command="cancel", description=l10n.cmd_cancel_desc),
    ]
    if is_admin:
        commands.append(BotCommand(command="admin", description=l10n.cmd_admin_desc))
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
