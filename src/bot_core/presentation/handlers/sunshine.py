"""Sunshine-bot presentation handlers: weather, digest reactions, collection, notes, test digest.

Responsibility:
    Handles all sunshine-bot MVP user and admin interactions:
    - Weather menu (`/weather`, MSU Main Building coords, Kirov, Noyabrsk, and
      free-text city lookup when FSM state is idle).
    - Morning digest reaction buttons (`heart`, `laugh`, `dislike`) updating DB
      weights for the blind nickname sampler while keeping the digest readable.
    - Favorite digests collection (`/collection` + paginated `PageCb`).
    - Admin `/note <text>`, `/notes`, one-tap note completion, and `/test_digest`
      plus 1-click `🧪 Тест дайджеста` / `🧪 Ещё дайджест` callback buttons.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.
    - Free-text city weather lookup strictly requires `StateFilter(None)` and
      `~F.text.startswith("/")` so it never intercepts FSM flows or commands.
    - Every admin command/callback verifies `user.is_admin` explicitly.

Dependencies:
    html, math, typing, aiogram, loguru, sqlalchemy,
    bot_core.application.*, bot_core.config.settings, bot_core.domain.*,
    bot_core.infrastructure.*, bot_core.lexicon.schema, bot_core.presentation.*.

Extension Point:
    Add Phase 2 saved-places / map / photo-memory handlers to this router or a sibling router.
"""

from __future__ import annotations

import html
import math
from typing import Final

from aiogram import F, Router
from aiogram.filters import Command, CommandObject, StateFilter
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.digest_service import DigestService
from bot_core.application.note_service import NoteService
from bot_core.config.settings import Settings
from bot_core.domain.models import User
from bot_core.domain.sunshine import ContextNote, DigestReaction
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherNotFoundError,
    WeatherSnapshot,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    DISLIKE_WEIGHT,
    HEART_WEIGHT,
    LAUGH_WEIGHT,
)
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import DigestReactCb, PageCb, SunshineCb
from bot_core.presentation.keyboards.common_kb import back_to_main_kb
from bot_core.presentation.keyboards.sunshine_kb import (
    COLLECTION_PAGE_SCOPE,
    collection_kb,
    notes_kb,
    post_reaction_kb,
    weather_card_kb,
    weather_menu_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder

router: Final[Router] = Router(name="sunshine")
_COLLECTION_PAGE_SIZE: Final[int] = 4
_PREVIEW_MAX_LEN: Final[int] = 160


def _resolve_wind_advice(l10n: LexiconSchema, wind_key: str) -> str:
    """Maps normalized wind advice key to the localized `botRW_weather.py` text."""
    mapping = {
        "calm": l10n.sunshine.weather_wind_calm,
        "breezy": l10n.sunshine.weather_wind_breezy,
        "strong": l10n.sunshine.weather_wind_strong,
        "storm": l10n.sunshine.weather_wind_storm,
    }
    return mapping.get(wind_key, l10n.sunshine.weather_wind_calm)


def _format_weather_card(l10n: LexiconSchema, snap: WeatherSnapshot) -> str:
    """Formats a normalized `WeatherSnapshot` into localized Telegram HTML."""
    daylight_line = (
        l10n.sunshine.weather_daylight_line.format(daylight=html.escape(snap.daylight_hm))
        if snap.daylight_hm
        else ""
    )
    return l10n.sunshine.weather_card.format(
        label=html.escape(snap.label),
        temp=f"{snap.temp_c:+d}",
        feels_like=f"{snap.feels_like_c:+d}",
        description=html.escape(snap.description),
        wind=snap.wind_speed_ms,
        wind_advice=_resolve_wind_advice(l10n, snap.wind_advice_key),
        humidity=snap.humidity_pct,
        daylight_line=daylight_line,
    )


def _format_note_when(l10n: LexiconSchema, note: ContextNote) -> str:
    """Formats optional note event date/time into a readable string."""
    parts: list[str] = []
    if note.event_date is not None:
        parts.append(note.event_date.strftime("%d.%m.%Y"))
    if note.event_time is not None:
        parts.append(note.event_time.strftime("%H:%M"))
    return " ".join(parts) if parts else l10n.sunshine.note_when_none


def _reaction_emoji(reaction: str) -> str:
    if reaction == DigestReaction.HEART.value:
        return "❤️"
    if reaction == DigestReaction.LAUGH.value:
        return "😂"
    return "⭐"


async def _render_collection_page(
    *,
    session: AsyncSession,
    user: User,
    settings: Settings,
    responder: Responder,
    page: int,
    force_new: bool = False,
) -> None:
    """Renders a paginated screen of favorite (`heart`/`laugh`) digests."""
    repo = SunshineRepository(session)
    offset = max(0, page - 1) * _COLLECTION_PAGE_SIZE
    items, total = await repo.list_favorites_page(
        user.id,
        offset=offset,
        limit=_COLLECTION_PAGE_SIZE,
    )
    if total == 0:
        await responder.show_screen(
            responder.l10n.sunshine.collection_empty,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=force_new,
        )
        return

    total_pages = max(1, math.ceil(total / _COLLECTION_PAGE_SIZE))
    clamped_page = min(max(1, page), total_pages)
    if clamped_page != page:
        items, total = await repo.list_favorites_page(
            user.id,
            offset=(clamped_page - 1) * _COLLECTION_PAGE_SIZE,
            limit=_COLLECTION_PAGE_SIZE,
        )

    lines: list[str] = [
        responder.l10n.sunshine.collection_title.format(
            total_count=total,
            page=clamped_page,
            total_pages=total_pages,
        )
    ]
    for digest in items:
        local_dt = digest.created_at.astimezone(settings.tz)
        plain = " ".join(digest.html_text.split())
        preview = plain[:_PREVIEW_MAX_LEN] + ("…" if len(plain) > _PREVIEW_MAX_LEN else "")
        lines.append(
            responder.l10n.sunshine.collection_item.format(
                reaction=_reaction_emoji(digest.reaction),
                date=local_dt.strftime("%d.%m.%Y"),
                word=html.escape(digest.display_word),
                preview=preview,
            )
        )

    await responder.show_screen(
        "\n\n".join(lines),
        reply_markup=collection_kb(responder.l10n, page=clamped_page, total_pages=total_pages),
        force_new=force_new,
    )


async def _render_notes_list(
    *,
    session: AsyncSession,
    responder: Responder,
    force_new: bool = False,
    banner: str | None = None,
) -> None:
    """Renders active admin context notes with one-tap completion buttons."""
    repo = SunshineRepository(session)
    notes = await repo.list_all_active_notes(limit=15)
    if not notes:
        body = responder.l10n.sunshine.notes_empty
        text = f"{banner}\n\n{body}" if banner else body
        await responder.show_screen(
            text,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=force_new,
        )
        return

    header = responder.l10n.sunshine.notes_title.format(count=len(notes))
    parts: list[str] = [f"{banner}\n\n{header}" if banner else header]
    for note in notes:
        parts.append(
            responder.l10n.sunshine.notes_item.format(
                id=note.id,
                when=html.escape(_format_note_when(responder.l10n, note)),
                summary=html.escape(note.summary),
            )
        )
    await responder.show_screen(
        "\n\n".join(parts),
        reply_markup=notes_kb(responder.l10n, notes),
        force_new=force_new,
    )


async def _run_admin_test_digest(
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
    force_new: bool = False,
) -> None:
    """Generates and sends a test digest to the admin with immediate progress feedback."""
    await responder.show_screen(
        responder.l10n.sunshine.test_digest_generating,
        force_new=force_new,
    )
    try:
        result = await digest_service.generate_and_send_digest(user.telegram_id)
    except Exception as exc:
        logger.exception("Manual test digest failed")
        await responder.show_screen(
            responder.l10n.sunshine.test_digest_failed.format(error=html.escape(str(exc))),
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    await responder.send_to(
        chat_id=user.telegram_id,
        text=responder.l10n.sunshine.test_digest_sent.format(
            base_word=html.escape(result.base_word),
            display_word=html.escape(result.display_word),
            source=html.escape(result.word_source),
        ),
    )


@router.message(Command("weather"))
async def cmd_weather(
    message: Message,
    settings: Settings,
    responder: Responder,
) -> None:
    """Opens the quick weather menu screen."""
    _ = message
    await responder.show_screen(
        responder.l10n.sunshine.weather_menu_title,
        reply_markup=weather_menu_kb(responder.l10n, settings.weather),
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "weather"))
async def cb_weather_menu(
    callback: CallbackQuery,
    settings: Settings,
    responder: Responder,
) -> None:
    """Renders the weather menu in place."""
    _ = callback
    await responder.show_screen(
        responder.l10n.sunshine.weather_menu_title,
        reply_markup=weather_menu_kb(responder.l10n, settings.weather),
    )


@router.callback_query(SunshineCb.filter(F.action == "weather_home"))
async def cb_weather_home(
    callback: CallbackQuery,
    *,
    settings: Settings,
    openweather_client: OpenWeatherClient,
    responder: Responder,
) -> None:
    """Fetches and renders hyperlocal home weather (MSU Main Building coords)."""
    _ = callback
    home = settings.weather.home
    try:
        snap = await openweather_client.get_by_coords(
            lat=home.lat,
            lon=home.lon,
            label=home.label,
            lang=responder.lang,
        )
    except WeatherClientError as exc:
        logger.warning("Home weather lookup failed: {}", exc)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, settings.weather),
        )
        return

    await responder.show_screen(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )


@router.callback_query(SunshineCb.filter(F.action == "weather_city"))
async def cb_weather_city(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    settings: Settings,
    openweather_client: OpenWeatherClient,
    responder: Responder,
) -> None:
    """Fetches and renders weather for one of the configured extra cities."""
    _ = callback
    cities = settings.weather.extra_cities
    if not (0 <= callback_data.item_id < len(cities)):
        await responder.show_screen(
            responder.l10n.sunshine.weather_menu_title,
            reply_markup=weather_menu_kb(responder.l10n, settings.weather),
        )
        return

    city = cities[callback_data.item_id]
    try:
        snap = await openweather_client.get_by_city(
            city.query,
            label=city.label,
            lang=responder.lang,
        )
    except WeatherClientError as exc:
        logger.warning("City weather lookup failed for {}: {}", city.query, exc)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, settings.weather),
        )
        return

    await responder.show_screen(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )


@router.message(Command("collection"))
async def cmd_collection(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    settings: Settings,
    responder: Responder,
) -> None:
    """Opens page 1 of the user's favorite digests collection."""
    _ = message
    await _render_collection_page(
        session=session,
        user=user,
        settings=settings,
        responder=responder,
        page=1,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "collection"))
async def cb_collection_open(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    user: User,
    settings: Settings,
    responder: Responder,
) -> None:
    """Opens page 1 of the favorite digests collection in place."""
    _ = callback
    await _render_collection_page(
        session=session,
        user=user,
        settings=settings,
        responder=responder,
        page=1,
    )


@router.callback_query(PageCb.filter(F.scope == COLLECTION_PAGE_SCOPE))
async def cb_collection_page(
    callback: CallbackQuery,
    callback_data: PageCb,
    *,
    session: AsyncSession,
    user: User,
    settings: Settings,
    responder: Responder,
) -> None:
    """Navigates between pages of the favorite digests collection."""
    _ = callback
    await _render_collection_page(
        session=session,
        user=user,
        settings=settings,
        responder=responder,
        page=callback_data.page,
    )


@router.callback_query(DigestReactCb.filter())
async def cb_digest_reaction(
    callback: CallbackQuery,
    callback_data: DigestReactCb,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Persists a digest reaction (`heart`/`laugh`/`dislike`) and keeps digest readable."""
    _ = callback
    reaction_map: dict[str, tuple[DigestReaction, float, str]] = {
        DigestReaction.HEART.value: (
            DigestReaction.HEART,
            HEART_WEIGHT,
            responder.l10n.sunshine.reaction_saved_heart,
        ),
        DigestReaction.LAUGH.value: (
            DigestReaction.LAUGH,
            LAUGH_WEIGHT,
            responder.l10n.sunshine.reaction_saved_laugh,
        ),
        DigestReaction.DISLIKE.value: (
            DigestReaction.DISLIKE,
            DISLIKE_WEIGHT,
            responder.l10n.sunshine.reaction_saved_dislike,
        ),
    }
    matched = reaction_map.get(callback_data.reaction)
    if matched is None:
        return

    reaction_enum, weight, confirmation = matched
    repo = SunshineRepository(session)
    digest = await repo.set_reaction(callback_data.digest_id, reaction_enum, weight)
    if digest is None:
        await responder.show_screen(
            responder.l10n.sunshine.reaction_missing,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    await session.commit()
    logger.info(
        "Digest reaction saved: digest_id={}, word={}, reaction={}",
        digest.id,
        digest.base_word,
        reaction_enum.value,
    )
    await responder.show_screen(
        f"{digest.html_text}\n\n<i>{confirmation}</i>",
        reply_markup=post_reaction_kb(responder.l10n, is_admin=user.is_admin),
    )


@router.message(Command("note"))
async def cmd_note(
    message: Message,
    command: CommandObject,
    *,
    session: AsyncSession,
    user: User,
    note_service: NoteService,
    responder: Responder,
) -> None:
    """Admin command parsing and storing a natural-language context note."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    raw_text = (command.args or "").strip()
    if not raw_text:
        await responder.show_screen(
            responder.l10n.sunshine.note_usage,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    note = await note_service.create_note_from_text(
        session=session,
        author_telegram_id=user.telegram_id,
        raw_text=raw_text,
    )
    await session.commit()
    await responder.show_screen(
        responder.l10n.sunshine.note_saved.format(
            summary=html.escape(note.summary),
            when=html.escape(_format_note_when(responder.l10n, note)),
        ),
        reply_markup=back_to_main_kb(responder.l10n),
        force_new=True,
    )


@router.message(Command("notes"))
async def cmd_notes(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin command listing active context notes with completion buttons."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    await _render_notes_list(session=session, responder=responder, force_new=True)


@router.callback_query(SunshineCb.filter(F.action == "note_done"))
async def cb_note_done(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin callback marking a context note as done and refreshing the list."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    repo = SunshineRepository(session)
    updated = await repo.mark_note_done(callback_data.item_id)
    if updated:
        await session.commit()
        banner = responder.l10n.sunshine.note_marked_done.format(id=callback_data.item_id)
    else:
        banner = responder.l10n.sunshine.note_not_found

    await _render_notes_list(session=session, responder=responder, banner=banner)


@router.message(Command("test_digest"))
async def cmd_test_digest(
    message: Message,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin command triggering an immediate morning digest sent to the admin chat."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    await _run_admin_test_digest(
        user=user,
        digest_service=digest_service,
        responder=responder,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "test_digest"))
async def cb_test_digest(
    callback: CallbackQuery,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin 1-click callback generating and sending a consecutive test digest."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    await _run_admin_test_digest(
        user=user,
        digest_service=digest_service,
        responder=responder,
        force_new=False,
    )


@router.message(StateFilter(None), F.text, ~F.text.startswith("/"))
async def msg_free_text_city_weather(
    message: Message,
    *,
    settings: Settings,
    openweather_client: OpenWeatherClient,
    responder: Responder,
) -> None:
    """Preserves botRW_weather.py UX: any plain-text message resolves live city weather."""
    city_query = (message.text or "").strip()
    if not city_query:
        return

    try:
        snap = await openweather_client.get_by_city(city_query, lang=responder.lang)
    except WeatherNotFoundError:
        await responder.show_screen(
            responder.l10n.sunshine.weather_not_found.format(city=html.escape(city_query)),
            reply_markup=weather_menu_kb(responder.l10n, settings.weather),
            force_new=True,
        )
        return
    except WeatherClientError as exc:
        logger.warning("Free-text weather lookup failed for '{}': {}", city_query, exc)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, settings.weather),
            force_new=True,
        )
        return

    await responder.show_screen(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
        force_new=True,
    )
