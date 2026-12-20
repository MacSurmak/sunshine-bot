"""Shared runtime bootstrap helpers reused by `main.py` and `scheduler_entry.py`.

Responsibility:
    Provides canonical directory resolution (`resolve_locales_dir`, `resolve_prompts_dir`)
    and aiogram `Bot` instantiation (`build_bot`) so standalone scheduler and main bot
    entrypoints never duplicate bootstrap wiring.

Invariants:
    - Zero module-level mutable state.
    - Uses `ParseMode.HTML` and optional Local Bot API routing strictly from `Settings`.

Dependencies:
    pathlib, aiogram, bot_core.config.settings.

Extension Point:
    Add other shared entrypoint factory helpers here whenever both `main.py` and
    `scheduler_entry.py` need the same infrastructure component.
"""

from __future__ import annotations

from pathlib import Path

from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.enums import ParseMode

from bot_core.config.settings import Settings


def resolve_project_subdir(dirname: str) -> Path:
    """Resolves a top-level project asset directory regardless of working directory."""
    cwd_path = Path(dirname)
    if cwd_path.is_dir():
        return cwd_path
    return Path(__file__).resolve().parents[2] / dirname


def resolve_locales_dir() -> Path:
    """Resolves the `locales/` directory cleanly regardless of current working directory."""
    return resolve_project_subdir("locales")


def resolve_prompts_dir() -> Path:
    """Resolves the `prompts/` directory cleanly regardless of current working directory."""
    return resolve_project_subdir("prompts")


def build_bot(settings: Settings) -> Bot:
    """Creates the aiogram `Bot`, routing via Local Bot API when configured."""
    token = settings.secrets.bot_token.get_secret_value()
    defaults = DefaultBotProperties(parse_mode=ParseMode.HTML)
    local_url = settings.telegram.local_api_url
    if local_url:
        session = AiohttpSession(
            api=TelegramAPIServer.from_base(local_url, is_local=True),
        )
        return Bot(token=token, session=session, default=defaults)
    return Bot(token=token, default=defaults)
