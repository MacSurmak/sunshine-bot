"""Unified application entrypoint with DI wiring, fail-fast checks, and SIGTERM handling.

Responsibility:
    Bootstraps all subsystems in deterministic order:
    1. Load & validate Settings (`config.yaml` + `.env` secrets)
    2. Configure Loguru + stdlib interception
    3. Load & parity-check YAML locales (`common`, `admin`, `errors`, `sunshine`)
    4. Initialize DatabaseManager (`SELECT 1`), RedisManager (`PING`), optional
       FernetVault, managed `httpx.AsyncClient`, OpenWeatherClient, OpenWebUiClient,
       and optional precomputed `NicknameSpace` (`.npz`)
    5. Assemble Bot, Dispatcher, outer middleware pipeline, ScreenManager,
       BroadcastService, DigestService, NoteService
    6. Start optional HealthServer and embedded APScheduler with daily morning digest cron
    7. Run either polling or aiohttp webhook server with clean SIGTERM graceful shutdown

Invariants:
    - Never calls `bot.delete_webhook(drop_pending_updates=True)` during webhook shutdown
      so rolling deployments never drop incoming Telegram updates.
    - All resources (scheduler, health server, webhook runner, HTTP client, bot session,
      Redis, DB) are released deterministically in `finally`.

Dependencies:
    asyncio, dataclasses, pathlib, signal, sys, aiogram, aiohttp, httpx, loguru, bot_core.*.

Extension Point:
    Register additional Phase 2 feature routers and cron jobs (e.g. evening reminder)
    alongside `sunshine_router` and `morning_digest`.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.enums import ParseMode
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core import __version__
from bot_core.application.broadcast import BroadcastService
from bot_core.application.digest_service import DigestService
from bot_core.application.modifier_orchestrator import ModifierOrchestrator
from bot_core.application.note_service import NoteService
from bot_core.config.settings import Settings, load_settings
from bot_core.domain.exceptions import StartupValidationError
from bot_core.infrastructure.clients.geo import (
    GeoTelemetryClient,
    WorldCityCatalog,
    load_world_city_catalog,
)
from bot_core.infrastructure.clients.immich import ImmichClient
from bot_core.infrastructure.clients.llm import OpenWebUiClient
from bot_core.infrastructure.clients.modifiers import (
    ClimateAnomalyClient,
    EarthNewsClient,
    OnThisDayClient,
    WikiSummaryClient,
)
from bot_core.infrastructure.clients.nominatim import ReverseGeocoderClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient
from bot_core.infrastructure.clients.searxng import SearxngClient
from bot_core.infrastructure.crypto.fernet import FernetVault
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.health.server import HealthServer
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    SamplerError,
    load_nickname_space,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.infrastructure.redis.client import RedisManager
from bot_core.infrastructure.scheduler.runner import SchedulerManager
from bot_core.lexicon.loader import LexiconRegistry, load_lexicon
from bot_core.logging_setup import configure_logging
from bot_core.presentation.handlers import build_root_router
from bot_core.presentation.handlers.sunshine import router as sunshine_router
from bot_core.presentation.keyboards.commands import set_bot_commands
from bot_core.presentation.messaging.screen_manager import ScreenManager
from bot_core.presentation.middlewares import (
    AuthMiddleware,
    DbSessionMiddleware,
    InstantCallbackAckMiddleware,
    ThrottlingMiddleware,
    UserContextMiddleware,
)


@dataclass(frozen=True)
class _SunshineBundle:
    """Bundled sunshine-bot domain clients and application services."""

    openweather_client: OpenWeatherClient
    reverse_geocoder_client: ReverseGeocoderClient
    digest_service: DigestService
    note_service: NoteService


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    """Registers SIGTERM and SIGINT handlers triggering graceful shutdown."""
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            logger.debug("Signal handler registration unsupported for {}", sig)


def _build_bot(settings: Settings) -> Bot:
    """Creates the aiogram Bot, routing via Local Bot API when configured."""
    token = settings.secrets.bot_token.get_secret_value()
    defaults = DefaultBotProperties(parse_mode=ParseMode.HTML)
    local_url = settings.telegram.local_api_url
    if local_url:
        logger.info("Using Local Telegram Bot API server at {}", local_url)
        session = AiohttpSession(
            api=TelegramAPIServer.from_base(local_url, is_local=True),
        )
        return Bot(token=token, session=session, default=defaults)
    return Bot(token=token, default=defaults)


async def _run_webhook(
    *,
    bot: Bot,
    dp: Dispatcher,
    settings: Settings,
    stop_event: asyncio.Event,
) -> None:
    """Starts the aiohttp webhook server and waits until `stop_event` is set."""
    webhook_url = f"{settings.webhook.base_url.rstrip('/')}{settings.webhook.path}"
    secret_token = (
        settings.secrets.webhook_secret.get_secret_value()
        if settings.secrets.webhook_secret is not None
        else None
    )
    await bot.set_webhook(url=webhook_url, secret_token=secret_token)
    logger.info("Webhook registered at {}", webhook_url)

    app = web.Application()
    handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=secret_token,
    )
    handler.register(app, path=settings.webhook.path)
    setup_application(app, dp, bot=bot)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=settings.webhook.host, port=settings.webhook.port)
    await site.start()
    logger.info(
        "Webhook server listening on http://{}:{}{}",
        settings.webhook.host,
        settings.webhook.port,
        settings.webhook.path,
    )
    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()
        logger.info("Webhook server stopped (webhook kept active for zero-downtime deploy)")


def _resolve_locales_dir() -> Path:
    """Resolves the locales directory cleanly regardless of current working directory."""
    cwd_locales = Path("locales")
    if cwd_locales.is_dir():
        return cwd_locales
    return Path(__file__).resolve().parents[2] / "locales"


def _resolve_prompts_dir() -> Path:
    """Resolves the prompts directory cleanly regardless of current working directory."""
    cwd_prompts = Path("prompts")
    if cwd_prompts.is_dir():
        return cwd_prompts
    return Path(__file__).resolve().parents[2] / "prompts"


def _load_optional_nickname_space(space_path_str: str) -> NicknameSpace | None:
    """Loads the precomputed `.npz` nickname space if present, warning gracefully if missing."""
    space_path = Path(space_path_str)
    if not space_path.is_file():
        logger.warning(
            "Nickname space file not found at '{}' — weather/notes work normally, "
            "digests will use weather-only fallback until the file is placed there.",
            space_path,
        )
        return None
    try:
        space = load_nickname_space(space_path)
    except SamplerError as exc:
        logger.error("Failed to load nickname space '{}': {}", space_path, exc)
        return None
    logger.info("Loaded NicknameSpace from '{}' ({} words)", space_path, space.words.shape[0])
    return space


def _load_optional_world_cities(cities_path_str: str) -> WorldCityCatalog | None:
    """Loads the GeoNames `world_cities.tsv.gz` catalog if present, warning gracefully if missing."""
    cities_path = Path(cities_path_str)
    if not cities_path.is_file():
        logger.warning(
            "World cities catalog not found at '{}' — run `make fetch-cities` to enable "
            "random GeoNames settlements in morning digests.",
            cities_path,
        )
        return None
    try:
        catalog = load_world_city_catalog(cities_path, include_polar_stations=True)
    except (OSError, ValueError) as exc:
        logger.error("Failed to load world cities catalog '{}': {}", cities_path, exc)
        return None
    logger.info(
        "Loaded WorldCityCatalog from '{}' ({} settlements across {} countries)",
        cities_path,
        catalog.total_cities,
        catalog.country_count,
    )
    return catalog


def _build_sunshine_bundle(
    *,
    settings: Settings,
    http_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    screen_manager: ScreenManager,
) -> _SunshineBundle:
    """Instantiates OpenWeather, OpenWebUI, NicknameSpace, and sunshine application services."""
    openweather_client = OpenWeatherClient(
        http_client=http_client,
        api_key=settings.secrets.openweather_api_key,
        timeout_sec=float(settings.weather.timeout_sec),
    )
    llm_client = OpenWebUiClient(
        http_client=http_client,
        base_url=settings.llm.base_url,
        api_key=settings.secrets.llm_api_key,
        model=settings.llm.model,
        timeout_sec=float(settings.llm.timeout_sec),
        knowledge_collection_id=settings.llm.knowledge_collection_id,
    )
    prompt_loader = PromptLoader(_resolve_prompts_dir())
    geo_client = GeoTelemetryClient(http_client=http_client)
    nickname_space = _load_optional_nickname_space(settings.digest.space_path)
    world_cities = _load_optional_world_cities(settings.digest.world_cities_path)
    searxng_url = settings.llm.searxng_url.strip()
    searxng_client = (
        SearxngClient(http_client=http_client, base_url=searxng_url)
        if searxng_url
        else None
    )
    reverse_geocoder = ReverseGeocoderClient(http_client=http_client)
    immich_client = (
        ImmichClient(
            http_client=http_client,
            base_url=settings.immich.base_url,
            api_key=settings.secrets.immich_api_key,
            timeout_sec=float(settings.immich.timeout_sec),
        )
        if settings.immich.enabled and settings.secrets.immich_api_key is not None
        else None
    )
    climate_client = ClimateAnomalyClient(http_client=http_client)
    earth_news_client = EarthNewsClient(http_client=http_client)
    wiki_client = WikiSummaryClient(http_client=http_client)
    on_this_day_client = OnThisDayClient(http_client=http_client)
    modifier_orchestrator = ModifierOrchestrator(
        weather_client=openweather_client,
        world_cities=world_cities,
        climate_client=climate_client,
        earth_news_client=earth_news_client,
        wiki_client=wiki_client,
        on_this_day_client=on_this_day_client,
        searxng_client=searxng_client,
        immich_client=immich_client,
        immich_album_id=settings.immich.album_id,
        reverse_geocoder=reverse_geocoder,
    )
    digest_service = DigestService(
        session_factory=session_factory,
        weather_client=openweather_client,
        llm_client=llm_client,
        prompt_loader=prompt_loader,
        screen_manager=screen_manager,
        settings=settings,
        nickname_space=nickname_space,
        geo_client=geo_client,
        world_cities=world_cities,
        searxng_client=searxng_client,
        modifier_orchestrator=modifier_orchestrator,
    )
    return _SunshineBundle(
        openweather_client=openweather_client,
        reverse_geocoder_client=reverse_geocoder,
        digest_service=digest_service,
        note_service=NoteService(
            llm_client=llm_client,
            prompt_loader=prompt_loader,
            settings=settings,
        ),
    )


def _build_dispatcher(
    *,
    settings: Settings,
    db_manager: DatabaseManager,
    redis_manager: RedisManager,
    lexicon: LexiconRegistry,
    screen_manager: ScreenManager,
    broadcast_service: BroadcastService,
    http_client: httpx.AsyncClient,
    vault: FernetVault | None,
    sunshine: _SunshineBundle,
) -> Dispatcher:
    """Wires DI keys, outer middleware pipeline, and core + sunshine routers."""
    dp = Dispatcher(storage=redis_manager.fsm_storage)
    dp["settings"] = settings
    dp["redis_client"] = redis_manager.client
    dp["lexicon"] = lexicon
    dp["screen_manager"] = screen_manager
    dp["broadcast_service"] = broadcast_service
    dp["http_client"] = http_client
    dp["vault"] = vault
    dp["openweather_client"] = sunshine.openweather_client
    dp["reverse_geocoder_client"] = sunshine.reverse_geocoder_client
    dp["digest_service"] = sunshine.digest_service
    dp["note_service"] = sunshine.note_service

    dp.update.outer_middleware(DbSessionMiddleware(db_manager.session_factory))
    dp.update.outer_middleware(
        UserContextMiddleware(
            settings=settings,
            redis_client=redis_manager.client,
            screen_manager=screen_manager,
        )
    )
    dp.update.outer_middleware(AuthMiddleware(settings))
    dp.update.outer_middleware(
        ThrottlingMiddleware(
            redis_client=redis_manager.client,
            throttling_settings=settings.throttling,
        )
    )
    dp.callback_query.middleware(InstantCallbackAckMiddleware())
    dp.include_router(build_root_router(extra_routers=[sunshine_router]))
    return dp


async def run_bot(settings: Settings) -> None:
    """Bootstraps all dependencies and runs the bot until shutdown."""
    configure_logging(settings.app.log_level, log_file=settings.app.log_file)
    logger.info("Starting {} v{}", settings.app.name, __version__)

    lexicon = load_lexicon(
        _resolve_locales_dir(),
        languages=settings.telegram.supported_languages,
        default_language=settings.telegram.default_language,
    )

    vault: FernetVault | None = None
    if settings.secrets.encryption_key is not None:
        vault = FernetVault(settings.secrets.encryption_key.get_secret_value())
        logger.info("FernetVault initialized (ENCRYPTION_KEY active)")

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
    broadcast_service = BroadcastService(
        bot=bot,
        session_factory=db_manager.session_factory,
    )
    sunshine = _build_sunshine_bundle(
        settings=settings,
        http_client=http_client,
        session_factory=db_manager.session_factory,
        screen_manager=screen_manager,
    )
    dp = _build_dispatcher(
        settings=settings,
        db_manager=db_manager,
        redis_manager=redis_manager,
        lexicon=lexicon,
        screen_manager=screen_manager,
        broadcast_service=broadcast_service,
        http_client=http_client,
        vault=vault,
        sunshine=sunshine,
    )
    await set_bot_commands(bot, lexicon)

    health_server: HealthServer | None = None
    if settings.health.enabled:
        health_server = HealthServer(
            bot=bot,
            db_manager=db_manager,
            redis_manager=redis_manager,
            host=settings.health.host,
            port=settings.health.port,
        )
        await health_server.start()

    scheduler_manager: SchedulerManager | None = None
    if settings.scheduler.enabled and not settings.scheduler.standalone_mode:
        scheduler_manager = SchedulerManager(settings.tz)
        scheduler_manager.add_cron_job(
            sunshine.digest_service.run_scheduled_morning_digest,
            job_id="morning_digest",
            hour=str(settings.digest.morning_hour),
            minute=str(settings.digest.morning_minute),
        )
        scheduler_manager.start()
        logger.info(
            "Scheduled morning_digest cron at {:02d}:{:02d} ({})",
            settings.digest.morning_hour,
            settings.digest.morning_minute,
            settings.app.timezone,
        )

    stop_event = asyncio.Event()
    _install_signal_handlers(stop_event)

    try:
        if settings.webhook.enabled:
            await _run_webhook(bot=bot, dp=dp, settings=settings, stop_event=stop_event)
        else:
            await bot.delete_webhook(drop_pending_updates=True)
            logger.info("Starting long-polling mode")
            await dp.start_polling(bot, handle_signals=True)
    finally:
        if scheduler_manager is not None:
            scheduler_manager.shutdown()
        if health_server is not None:
            await health_server.stop()
        await http_client.aclose()
        await bot.session.close()
        await redis_manager.close()
        await db_manager.dispose()
        logger.info("Graceful shutdown complete")


def main() -> None:
    """CLI entrypoint with fail-fast startup error reporting."""
    try:
        settings = load_settings()
        asyncio.run(run_bot(settings))
    except StartupValidationError as exc:
        logger.critical("Startup validation failed: {}", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Stopped via KeyboardInterrupt")


if __name__ == "__main__":
    main()
