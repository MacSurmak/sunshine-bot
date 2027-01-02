"""Unified application entrypoint with DI wiring, fail-fast checks, and SIGTERM handling.

Responsibility:
    Bootstraps all subsystems in deterministic order:
    1. Load & validate Settings (`config.yaml` + `.env` secrets)
    2. Configure Loguru + stdlib interception
    3. Load & parity-check YAML locales (`common`, `admin`, `errors`, `sunshine`)
    4. Initialize DatabaseManager (`SELECT 1`), RedisManager (`PING`), optional
       FernetVault, managed `httpx.AsyncClient`, OpenWeatherClient, OpenWebUiClient,
       and optional precomputed `NicknameSpace` (`.npz`)
    5. Assemble `ModifierRegistry`, `SubagentRunner`, Bot, Dispatcher, outer
       middleware pipeline, ScreenManager, BroadcastService, DigestService, NoteService
    6. Start optional HealthServer and embedded APScheduler with declarative
       `settings.digest.slots` cron jobs
    7. Run either polling or aiohttp webhook server with clean SIGTERM graceful shutdown

Invariants:
    - Never calls `bot.delete_webhook(drop_pending_updates=True)` during webhook shutdown
      so rolling deployments never drop incoming Telegram updates.
    - All resources (scheduler, health server, webhook runner, HTTP client, bot session,
      Redis, DB) are released deterministically in `finally`.

Dependencies:
    asyncio, dataclasses, functools, pathlib, signal, sys, aiogram, aiohttp, httpx,
    loguru, sqlalchemy.ext.asyncio, bot_core.*.

Extension Point:
    Register new `ModifierAdapter` plugins in `_build_modifier_registry` and reference
    their IDs in `config.yaml` `digest.slots`.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core import __version__
from bot_core.application.broadcast import BroadcastService
from bot_core.application.chat_agent import ChatAgentService
from bot_core.application.chat_coordinator import ChatCoordinator
from bot_core.application.daily_planner import DailyPlan, DailyPlanStore
from bot_core.application.digest_service import DigestService
from bot_core.application.note_service import NoteService
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.pipeline.modifiers import (
    EarthNewsModifier,
    ImmichMemoryModifier,
    MuseumObjectModifier,
    NicknameModifier,
    NotesModifier,
    ThisDayInHistoryModifier,
    WeatherModifier,
    WorldCityModifier,
)
from bot_core.application.pipeline.registry import ModifierRegistry
from bot_core.application.pipeline.subagent import SubagentRunner
from bot_core.application.word_overrides import WordEmbedWorker
from bot_core.bootstrap import (
    build_bot,
    build_http_client,
    resolve_locales_dir,
    resolve_prompts_dir,
    run_cli_entrypoint,
)
from bot_core.config.settings import Settings
from bot_core.domain.exceptions import StartupValidationError
from bot_core.infrastructure.clients.embedder import EmbedderClient
from bot_core.infrastructure.clients.geo import (
    GeoTelemetryClient,
    WorldCityCatalog,
    load_world_city_catalog,
)
from bot_core.infrastructure.clients.immich import ImmichClient
from bot_core.infrastructure.clients.llm import OpenWebUiClient
from bot_core.infrastructure.clients.modifiers import ClimateAnomalyClient
from bot_core.infrastructure.clients.museum import MuseumClient
from bot_core.infrastructure.clients.nominatim import ReverseGeocoderClient
from bot_core.infrastructure.clients.openalex import OpenAlexClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient
from bot_core.infrastructure.clients.searxng import SearxngClient
from bot_core.infrastructure.crypto.fernet import FernetVault
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.health.server import HealthServer
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    NicknameSpaceStore,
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
from bot_core.presentation.messaging.digest_delivery import TelegramDigestDelivery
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
    nickname_space_store: NicknameSpaceStore | None
    embedder_client: EmbedderClient | None
    llm_client: OpenWebUiClient
    prompt_loader: PromptLoader
    pinned_store: PinnedNicknameStore


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    """Registers SIGTERM and SIGINT handlers triggering graceful shutdown."""
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            logger.debug("Signal handler registration unsupported for {}", sig)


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


def _load_optional_nickname_space(space_path_str: str) -> NicknameSpace | None:
    """Loads the precomputed `.npz` nickname space if present, warning gracefully if missing."""
    space_path = Path(space_path_str)
    if not space_path.is_file():
        logger.warning(
            "Nickname space file not found at '{}' — weather/notes work normally, "
            "digests will fail fast until the file is placed there.",
            space_path,
        )
        return None
    try:
        space = load_nickname_space(space_path)
    except SamplerError as exc:
        msg = f"Corrupted nickname space '{space_path}': {exc}"
        raise StartupValidationError(msg) from exc
    logger.info("Loaded NicknameSpace from '{}' ({} words)", space_path, space.words.shape[0])
    return space


def _load_optional_world_cities(cities_path_str: str) -> WorldCityCatalog | None:
    """Loads the GeoNames `world_cities.tsv.gz` catalog if present, warning gracefully if missing."""
    cities_path = Path(cities_path_str)
    if not cities_path.is_file():
        logger.warning(
            "World cities catalog not found at '{}' — run `make fetch-cities` to enable "
            "random GeoNames settlements in digests.",
            cities_path,
        )
        return None
    try:
        catalog = load_world_city_catalog(cities_path, include_polar_stations=True)
    except (OSError, ValueError) as exc:
        msg = f"Corrupted world cities catalog '{cities_path}': {exc}"
        raise StartupValidationError(msg) from exc
    logger.info(
        "Loaded WorldCityCatalog from '{}' ({} settlements across {} countries)",
        cities_path,
        catalog.total_cities,
        catalog.country_count,
    )
    return catalog


def _build_modifier_registry(
    *,
    settings: Settings,
    openweather_client: OpenWeatherClient,
    geo_client: GeoTelemetryClient,
    climate_client: ClimateAnomalyClient,
    reverse_geocoder: ReverseGeocoderClient,
    nickname_space_store: NicknameSpaceStore | None,
    world_cities: WorldCityCatalog | None,
    immich_client: ImmichClient | None,
    searxng_client: SearxngClient | None,
    openalex_client: OpenAlexClient,
    museum_client: MuseumClient,
    pinned_store: PinnedNicknameStore,
) -> ModifierRegistry:
    """Registers all active v3.0 DAG modifier adapters based on live configuration."""
    registry = ModifierRegistry(
        [
            NotesModifier(),
            WeatherModifier(
                forecast_tomorrow=False,
                weather_client=openweather_client,
                geo_client=geo_client,
                climate_client=climate_client,
            ),
            WeatherModifier(
                forecast_tomorrow=True,
                weather_client=openweather_client,
                geo_client=geo_client,
                climate_client=climate_client,
            ),
        ]
    )
    if nickname_space_store is not None:
        registry.register(
            NicknameModifier(
                space=nickname_space_store,
                taste_count=settings.digest.taste_count,
                explore_count=settings.digest.explore_count,
                history_context_days=settings.digest.history_context_days,
                pinned_store=pinned_store,
            )
        )
    if world_cities is not None:
        registry.register(WorldCityModifier(world_cities=world_cities, searxng_client=searxng_client))
    if immich_client is not None and settings.immich.album_id.strip():
        registry.register(
            ImmichMemoryModifier(
                immich_client=immich_client,
                album_id=settings.immich.album_id,
                reverse_geocoder=reverse_geocoder,
                climate_client=climate_client,
            )
        )
    registry.register(EarthNewsModifier(openalex_client=openalex_client))
    registry.register(MuseumObjectModifier(museum_client=museum_client, searxng_client=searxng_client))
    registry.register(ThisDayInHistoryModifier(searxng_client=searxng_client))
    logger.info("Registered {} DAG modifiers: {}", len(registry.all_ids()), registry.all_ids())
    return registry


def _build_sunshine_bundle(
    *,
    settings: Settings,
    http_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    screen_manager: ScreenManager,
    pinned_store: PinnedNicknameStore,
) -> _SunshineBundle:
    """Instantiates OpenWeather, OpenWebUI, ModifierRegistry, and sunshine application services."""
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
    )
    prompt_loader = PromptLoader(resolve_prompts_dir())
    geo_client = GeoTelemetryClient(http_client=http_client)
    nickname_space = _load_optional_nickname_space(settings.digest.space_path)
    nickname_space_store = (
        NicknameSpaceStore(path=Path(settings.digest.space_path), space=nickname_space)
        if nickname_space is not None
        else None
    )
    embedder_url = settings.digest.embedder_url.strip()
    embedder_client = (
        EmbedderClient(http_client=http_client, endpoint_url=embedder_url)
        if embedder_url
        else None
    )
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
    openalex_client = OpenAlexClient(http_client=http_client)
    museum_client = MuseumClient(http_client=http_client)
    registry = _build_modifier_registry(
        settings=settings,
        openweather_client=openweather_client,
        geo_client=geo_client,
        climate_client=climate_client,
        reverse_geocoder=reverse_geocoder,
        nickname_space_store=nickname_space_store,
        world_cities=world_cities,
        immich_client=immich_client,
        searxng_client=searxng_client,
        openalex_client=openalex_client,
        museum_client=museum_client,
        pinned_store=pinned_store,
    )
    subagent_runner = SubagentRunner(llm_client=llm_client, prompt_loader=prompt_loader, max_concurrency=1)
    digest_service = DigestService(
        session_factory=session_factory,
        llm_client=llm_client,
        prompt_loader=prompt_loader,
        delivery=TelegramDigestDelivery(screen_manager),
        settings=settings,
        registry=registry,
        subagent_runner=subagent_runner,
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
        nickname_space_store=nickname_space_store,
        embedder_client=embedder_client,
        llm_client=llm_client,
        prompt_loader=prompt_loader,
        pinned_store=pinned_store,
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
    daily_plan_store: DailyPlanStore,
    reroll_plan_cb: Callable[[], Awaitable[DailyPlan]],
    chat_agent: ChatAgentService,
    embed_worker: WordEmbedWorker,
    chat_coordinator: ChatCoordinator,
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
    dp["nickname_space_store"] = sunshine.nickname_space_store
    dp["embedder_client"] = sunshine.embedder_client
    dp["daily_plan_store"] = daily_plan_store
    dp["reroll_plan_cb"] = reroll_plan_cb
    dp["chat_agent"] = chat_agent
    dp["embed_worker"] = embed_worker
    dp["chat_coordinator"] = chat_coordinator

    dp.update.outer_middleware(DbSessionMiddleware(db_manager.session_factory))
    dp.update.outer_middleware(
        UserContextMiddleware(
            settings=settings,
            redis_client=redis_manager.client,
            screen_manager=screen_manager,
            chat_coordinator=chat_coordinator,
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


_PLAN_JOB_PREFIX: str = "digest_plan_"


def _schedule_daily_plan_jobs(
    *,
    scheduler_manager: SchedulerManager,
    plan: DailyPlan,
    now_local: datetime,
    digest_service: DigestService,
) -> None:
    """Replaces all `digest_plan_*` jobs with one-shot date jobs for remaining entries today."""
    scheduler_manager.remove_jobs_with_prefix(_PLAN_JOB_PREFIX)
    scheduled_labels: list[str] = []
    for entry in plan.entries:
        if entry.run_at <= now_local:
            continue
        scheduler_manager.add_date_job(
            partial(digest_service.run_planned_digest, entry),
            job_id=f"{_PLAN_JOB_PREFIX}{plan.plan_date.isoformat()}_{entry.index}",
            run_date=entry.run_at,
        )
        scheduled_labels.append(
            f"{entry.run_at.strftime('%H:%M')} [{','.join(entry.modifier_ids)}]"
        )
    logger.info(
        "Scheduled daily plan for {} ({} upcoming): {}",
        plan.plan_date.isoformat(),
        len(scheduled_labels),
        "; ".join(scheduled_labels) if scheduled_labels else "none remaining",
    )


async def _ensure_and_schedule_today_plan(
    *,
    daily_plan_store: DailyPlanStore,
    scheduler_manager: SchedulerManager | None,
    settings: Settings,
    digest_service: DigestService,
) -> DailyPlan:
    """Loads or generates today's plan in Redis and schedules upcoming APScheduler jobs."""
    now_local = datetime.now(settings.tz)
    history = await digest_service.planner_history()
    registered_ids = frozenset(desc.id for desc in digest_service.registered_modifiers())
    plan = await daily_plan_store.get_or_create_plan(
        plan_date=now_local.date(),
        settings=settings.digest,
        registered_ids=registered_ids,
        recent_sets=history.recent_modifier_sets,
        modifier_multipliers=history.modifier_multipliers,
    )
    if scheduler_manager is not None:
        _schedule_daily_plan_jobs(
            scheduler_manager=scheduler_manager,
            plan=plan,
            now_local=now_local,
            digest_service=digest_service,
        )
    return plan


async def _start_embed_worker_with_recovery(
    *,
    embed_worker: WordEmbedWorker,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Starts the background embed worker and queues any DB rated words missing from `.npz`."""
    embed_worker.start()
    if not embed_worker.is_configured:
        return
    async with session_factory() as session:
        word_overrides = await SunshineRepository(session).list_word_overrides()
    recovered = embed_worker.enqueue([item.word for item in word_overrides])
    logger.info("WordEmbedWorker started (queued_recovery={})", len(recovered))


async def _start_scheduler_with_today_plan(
    *,
    scheduler_manager: SchedulerManager | None,
    daily_plan_store: DailyPlanStore,
    settings: Settings,
    digest_service: DigestService,
) -> None:
    """Registers the 00:05 daily planner cron job and schedules today's remaining digests."""
    if scheduler_manager is None:
        return

    async def _daily_planner_job() -> None:
        await _ensure_and_schedule_today_plan(
            daily_plan_store=daily_plan_store,
            scheduler_manager=scheduler_manager,
            settings=settings,
            digest_service=digest_service,
        )

    scheduler_manager.add_cron_job(
        _daily_planner_job,
        job_id="digest_daily_planner",
        hour="0",
        minute="5",
    )
    await _ensure_and_schedule_today_plan(
        daily_plan_store=daily_plan_store,
        scheduler_manager=scheduler_manager,
        settings=settings,
        digest_service=digest_service,
    )
    scheduler_manager.start()


async def _start_health_server(
    *,
    settings: Settings,
    bot: Bot,
    db_manager: DatabaseManager,
    redis_manager: RedisManager,
) -> HealthServer | None:
    if not settings.health.enabled:
        return None
    health_server = HealthServer(
        bot=bot,
        db_manager=db_manager,
        redis_manager=redis_manager,
        host=settings.health.host,
        port=settings.health.port,
    )
    await health_server.start()
    return health_server


async def _sync_plan_to_scheduler(
    updated: DailyPlan,
    *,
    scheduler_manager: SchedulerManager | None,
    settings: Settings,
    digest_service: DigestService,
) -> None:
    if scheduler_manager is not None:
        _schedule_daily_plan_jobs(
            scheduler_manager=scheduler_manager,
            plan=updated,
            now_local=datetime.now(settings.tz),
            digest_service=digest_service,
        )


async def _reroll_plan_and_sync(
    *,
    daily_plan_store: DailyPlanStore,
    scheduler_manager: SchedulerManager | None,
    settings: Settings,
    digest_service: DigestService,
) -> DailyPlan:
    now_local = datetime.now(settings.tz)
    history = await digest_service.planner_history()
    registered_ids = frozenset(desc.id for desc in digest_service.registered_modifiers())
    updated = await daily_plan_store.reroll_remaining_plan(
        now_local=now_local,
        settings=settings.digest,
        registered_ids=registered_ids,
        recent_sets=history.recent_modifier_sets,
        modifier_multipliers=history.modifier_multipliers,
    )
    await _sync_plan_to_scheduler(
        updated,
        scheduler_manager=scheduler_manager,
        settings=settings,
        digest_service=digest_service,
    )
    return updated


async def run_bot(settings: Settings) -> None:
    """Bootstraps all dependencies and runs the bot until shutdown."""
    configure_logging(settings.app.log_level, log_file=settings.app.log_file)
    logger.info("Starting {} v{}", settings.app.name, __version__)

    lexicon = load_lexicon(
        resolve_locales_dir(),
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
    http_client = build_http_client()

    await db_manager.verify_connectivity()
    await redis_manager.verify_connectivity()

    bot = build_bot(settings)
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
    pinned_store = PinnedNicknameStore(redis_manager.client)
    sunshine = _build_sunshine_bundle(
        settings=settings,
        http_client=http_client,
        session_factory=db_manager.session_factory,
        screen_manager=screen_manager,
        pinned_store=pinned_store,
    )
    daily_plan_store = DailyPlanStore(redis_manager.client, tz=settings.tz)
    scheduler_manager: SchedulerManager | None = (
        SchedulerManager(settings.tz)
        if settings.scheduler.enabled and not settings.scheduler.standalone_mode
        else None
    )

    reroll_today_plan = partial(
        _reroll_plan_and_sync,
        daily_plan_store=daily_plan_store,
        scheduler_manager=scheduler_manager,
        settings=settings,
        digest_service=sunshine.digest_service,
    )
    sync_today_plan = partial(
        _sync_plan_to_scheduler,
        scheduler_manager=scheduler_manager,
        settings=settings,
        digest_service=sunshine.digest_service,
    )

    async def _notify_embed_result(chat_id: int, message_html: str) -> None:
        await screen_manager.send_notice(chat_id=chat_id, text=message_html)

    embed_worker = WordEmbedWorker(
        space_store=sunshine.nickname_space_store,
        embedder=sunshine.embedder_client,
        notify_cb=_notify_embed_result,
    )
    chat_coordinator = ChatCoordinator(debounce_sec=1.5)
    chat_agent = ChatAgentService(
        llm_client=sunshine.llm_client,
        prompt_loader=sunshine.prompt_loader,
        openweather_client=sunshine.openweather_client,
        settings=settings,
        nickname_space_store=sunshine.nickname_space_store,
        embedder_client=sunshine.embedder_client,
        embed_worker=embed_worker,
        pinned_store=sunshine.pinned_store,
        daily_plan_store=daily_plan_store,
        reroll_plan_cb=reroll_today_plan,
        sync_plan_cb=sync_today_plan,
        registered_modifier_ids=frozenset(d.id for d in sunshine.digest_service.registered_modifiers()),
        modifier_titles={d.id: d.title_ru for d in sunshine.digest_service.registered_modifiers()},
        redis_client=redis_manager.client,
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
        daily_plan_store=daily_plan_store,
        reroll_plan_cb=reroll_today_plan,
        chat_agent=chat_agent,
        embed_worker=embed_worker,
        chat_coordinator=chat_coordinator,
    )
    await set_bot_commands(bot, lexicon)

    health_server = await _start_health_server(
        settings=settings,
        bot=bot,
        db_manager=db_manager,
        redis_manager=redis_manager,
    )

    await _start_scheduler_with_today_plan(
        scheduler_manager=scheduler_manager,
        daily_plan_store=daily_plan_store,
        settings=settings,
        digest_service=sunshine.digest_service,
    )

    await _start_embed_worker_with_recovery(
        embed_worker=embed_worker,
        session_factory=db_manager.session_factory,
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
        await embed_worker.stop()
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
    exit_code = run_cli_entrypoint(run_bot, component_label="Bot")
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
