"""Lightweight aiohttp healthcheck server for Docker/Kubernetes probes.

Responsibility:
    Serves `/health/live` (process alive) and `/health/ready` (verifies Telegram API,
    database `SELECT 1`, and internal Redis `PING`) in both polling and webhook modes.

Invariants:
    - Cleanly stops via `AppRunner.cleanup()` on SIGTERM without hanging event loops.
    - Reports explicit 503 status with failure reason when any dependency is unhealthy.

Dependencies:
    aiohttp, aiogram, loguru, bot_core.infrastructure.db.engine,
    bot_core.infrastructure.redis.client.

Extension Point:
    Extend `_handle_ready` to probe external business dependencies if critical.
"""

from __future__ import annotations

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiohttp import web
from loguru import logger
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from bot_core.domain.exceptions import StartupValidationError
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.redis.client import RedisManager


class HealthServer:
    """Manages an internal aiohttp server exposing /health/live and /health/ready."""

    def __init__(
        self,
        *,
        bot: Bot,
        db_manager: DatabaseManager,
        redis_manager: RedisManager,
        host: str,
        port: int,
    ) -> None:
        """Configures the healthcheck server with core infrastructure dependencies."""
        self._bot = bot
        self._db_manager = db_manager
        self._redis_manager = redis_manager
        self._host = host
        self._port = port
        self._runner: web.AppRunner | None = None

    async def _handle_live(self, request: web.Request) -> web.Response:
        """Returns 200 OK while the event loop is responsive."""
        _ = request
        return web.Response(text="OK", status=200)

    async def _handle_ready(self, request: web.Request) -> web.Response:
        """Checks Telegram API, DB, and Redis connectivity."""
        _ = request
        try:
            await self._bot.get_me()
            await self._db_manager.verify_connectivity()
            await self._redis_manager.verify_connectivity()
        except (TelegramAPIError, StartupValidationError) as exc:
            logger.warning("Readiness probe failed: {}", exc)
            return web.Response(text=f"UNAVAILABLE: {type(exc).__name__}", status=503)
        except (SQLAlchemyError, RedisError) as exc:
            logger.warning("Readiness probe failed: {}", exc)
            return web.Response(text=f"UNAVAILABLE: {type(exc).__name__}", status=503)
        return web.Response(text="OK", status=200)

    async def start(self) -> None:
        """Starts the aiohttp healthcheck HTTP listener."""
        app = web.Application()
        app.router.add_get("/health/live", self._handle_live)
        app.router.add_get("/health/ready", self._handle_ready)
        runner = web.AppRunner(app)
        await runner.setup()
        self._runner = runner
        site = web.TCPSite(runner, host=self._host, port=self._port)
        await site.start()
        logger.info("Healthcheck server listening on http://{}:{}", self._host, self._port)

    async def stop(self) -> None:
        """Shuts down the aiohttp healthcheck listener cleanly."""
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            logger.info("Healthcheck server stopped")
