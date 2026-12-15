"""Standalone APScheduler worker entrypoint for multi-replica webhook deployments.

Responsibility:
    Runs scheduled cron jobs and timers in a dedicated process when
    `scheduler.standalone_mode: true` is configured, preventing duplicate job
    execution across scaled bot replicas.

Invariants:
    - Shares the exact same `load_settings()`, `DatabaseManager`, `RedisManager`,
      `ScreenManager`, `FernetVault`, `httpx.AsyncClient`, and `LexiconRegistry`
      contracts as `main.py`.

Dependencies:
    asyncio, pathlib, signal, sys, aiogram, httpx, loguru, bot_core.*.

Extension Point:
    Register business cron jobs (e.g. daily morning digest) on `scheduler_manager`
    inside `run_scheduler()`.
"""

from __future__ import annotations

import asyncio
import signal
import sys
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
from bot_core.infrastructure.crypto.fernet import FernetVault
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.redis.client import RedisManager
from bot_core.infrastructure.scheduler.runner import SchedulerManager
from bot_core.lexicon.loader import load_lexicon
from bot_core.logging_setup import configure_logging
from bot_core.presentation.messaging.screen_manager import ScreenManager


def _resolve_locales_dir() -> Path:
    """Resolves the locales directory cleanly regardless of current working directory."""
    cwd_locales = Path("locales")
    if cwd_locales.is_dir():
        return cwd_locales
    return Path(__file__).resolve().parents[2] / "locales"


def _build_bot(settings: Settings) -> Bot:
    """Creates the aiogram Bot, routing via Local Bot API when configured."""
    token = settings.secrets.bot_token.get_secret_value()
    defaults = DefaultBotProperties(parse_mode=ParseMode.HTML)
    local_url = settings.telegram.local_api_url
    if local_url:
        session = AiohttpSession(
            api=TelegramAPIServer.from_base(local_url, is_local=True),
        )
        return Bot(token=token, session=session, default=defaults)
    return Bot(token=token, default=defaults)


async def run_scheduler(settings: Settings) -> None:
    """Bootstraps DB, Redis, Bot, ScreenManager, and APScheduler until SIGTERM."""
    configure_logging(settings.app.log_level, log_file=settings.app.log_file)
    logger.info("Starting standalone scheduler worker for {}", settings.app.name)

    lexicon = load_lexicon(
        _resolve_locales_dir(),
        languages=settings.telegram.supported_languages,
        default_language=settings.telegram.default_language,
    )
    vault: FernetVault | None = None
    if settings.secrets.encryption_key is not None:
        vault = FernetVault(settings.secrets.encryption_key.get_secret_value())

    db_manager = DatabaseManager(
        settings.secrets.db_dsn.get_secret_value(),
        settings.database,
    )
    redis_manager = RedisManager(
        settings.secrets.redis_url.get_secret_value(),
        settings.redis,
    )
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(15.0, connect=5.0),
        follow_redirects=True,
    )
    await db_manager.verify_connectivity()
    await redis_manager.verify_connectivity()

    bot = _build_bot(settings)
    screen_manager = ScreenManager(
        bot=bot,
        redis_client=redis_manager.client,
        session_factory=db_manager.session_factory,
        lexicon=lexicon,
    )
    # Extension point: pass screen_manager, http_client, and vault to registered cron jobs
    _ = (screen_manager, http_client, vault)

    scheduler_manager = SchedulerManager(settings.tz)
    scheduler_manager.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            logger.debug("Signal handler unsupported for {}", sig)

    try:
        await stop_event.wait()
    finally:
        scheduler_manager.shutdown()
        await http_client.aclose()
        await bot.session.close()
        await redis_manager.close()
        await db_manager.dispose()
        logger.info("Standalone scheduler stopped cleanly")


def main() -> None:
    """CLI entrypoint for standalone scheduler worker."""
    try:
        settings = load_settings()
        asyncio.run(run_scheduler(settings))
    except StartupValidationError as exc:
        logger.critical("Scheduler startup validation failed: {}", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Scheduler stopped via KeyboardInterrupt")


if __name__ == "__main__":
    main()
