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

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.enums import ParseMode
from loguru import logger

from bot_core.config.settings import Settings, load_settings
from bot_core.domain.exceptions import StartupValidationError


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


def build_http_client(*, timeout_sec: float = 15.0, connect_sec: float = 5.0) -> httpx.AsyncClient:
    """Creates the shared outbound `httpx.AsyncClient` with standard timeouts and redirects."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_sec, connect=connect_sec),
        follow_redirects=True,
    )


def run_cli_entrypoint(
    runner: Callable[[Settings], Awaitable[None]],
    *,
    component_label: str,
) -> int:
    """Runs an async service entrypoint and returns a process exit code (`0` or `1`)."""
    try:
        settings = load_settings()
        asyncio.run(runner(settings))
    except StartupValidationError as exc:
        logger.critical("{} startup validation failed: {}", component_label, exc)
        return 1
    except KeyboardInterrupt:
        logger.info("{} stopped via KeyboardInterrupt", component_label)
    return 0
