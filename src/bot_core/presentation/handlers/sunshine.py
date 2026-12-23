"""Sunshine-bot presentation handlers: weather, saved places, digest reactions, collection, notes, test digest.

Responsibility:
    Handles all sunshine-bot user and admin interactions:
    - Weather menu (`/weather`, DB-backed `SavedPlace` buttons, and free-text city
      lookup when FSM state is idle).
    - Admin saved places management (`/places`, 1-click active `is_current` switching,
      live-validated place addition via `PlaceAddState`, and deletion).
    - Five-point digest rating buttons (`1`..`5`) updating DB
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
    Add future sunshine-bot feature handlers to this router or a sibling router.
"""

from __future__ import annotations

import html
import math
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Final

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.daily_planner import DailyPlan, DailyPlanStore
from bot_core.application.digest_service import DigestService
from bot_core.application.digest_trace import build_progress_body, format_admin_trace_html
from bot_core.application.note_service import NoteService
from bot_core.config.settings import Settings
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import format_russian_date, format_signed_int
from bot_core.domain.models import User
from bot_core.domain.sunshine import ContextNote, DigestReaction, PetName, SavedPlace
from bot_core.infrastructure.clients.embedder import EmbedderClient, EmbedderError
from bot_core.infrastructure.clients.llm import LlmClientError
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherNotFoundError,
    WeatherSnapshot,
    resolve_city_candidates,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    RATING_WEIGHTS,
    NicknameSpaceStore,
    SamplerError,
)
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import (
    DigestReactCb,
    PageCb,
    PlaceLevelCb,
    SunshineCb,
    TestBuilderCb,
    WeatherPickCb,
)
from bot_core.presentation.keyboards.common_kb import back_to_main_kb
from bot_core.presentation.keyboards.sunshine_kb import (
    COLLECTION_PAGE_SCOPE,
    collection_kb,
    daily_plan_kb,
    note_saved_kb,
    notes_kb,
    pet_names_kb,
    place_alias_kb,
    place_cancel_kb,
    place_levels_kb,
    places_manage_kb,
    post_reaction_kb,
    test_builder_kb,
    weather_card_kb,
    weather_menu_kb,
    weather_pick_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.states import NoteAddState, PetNameAddState, PlaceAddState

router: Final[Router] = Router(name="sunshine")
_COLLECTION_PAGE_SIZE: Final[int] = 4
_PREVIEW_MAX_LEN: Final[int] = 160
_MAX_PLACE_NAME_LEN: Final[int] = 64
_TEST_BUILDER_KEY: Final[str] = "test_builder_selected"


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
        temp=format_signed_int(snap.temp_c),
        feels_like=format_signed_int(snap.feels_like_c),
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
    if reaction in RATING_WEIGHTS:
        return f"⭐ {reaction}/5"
    return "⭐"


async def _load_saved_places(session: AsyncSession) -> list[SavedPlace]:
    """Returns DB-backed `saved_places` ordered with the current location first."""
    repo = SunshineRepository(session)
    return await repo.list_places()


async def _render_places_manage(
    *,
    session: AsyncSession,
    responder: Responder,
    force_new: bool = False,
    banner: str | None = None,
) -> None:
    """Renders the admin saved-places management screen."""
    places = await _load_saved_places(session)
    title = responder.l10n.sunshine.places_title.format(count=len(places))
    text = f"{banner}\n\n{title}" if banner else title
    await responder.show_screen(
        text,
        reply_markup=places_manage_kb(responder.l10n, places),
        force_new=force_new,
    )


async def _render_collection_page(
    *,
    session: AsyncSession,
    settings: Settings,
    responder: Responder,
    page: int,
    force_new: bool = False,
) -> None:
    """Renders a paginated screen of shared favorite (`heart`/`laugh`) digests."""
    repo = SunshineRepository(session)
    offset = max(0, page - 1) * _COLLECTION_PAGE_SIZE
    items, total = await repo.list_favorites_page(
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
            reply_markup=notes_kb(responder.l10n, []),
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


async def _edit_or_send_profiling(
    *,
    status_msg: Message | None,
    responder: Responder,
    chat_id: int,
    final_body: str,
) -> None:
    """Preserves the live profiling trace permanently in place (falling back to a notice)."""
    if status_msg is not None:
        try:
            await status_msg.edit_text(final_body)
            return
        except TelegramAPIError as exc:
            logger.debug("Final profiling edit skipped: {}", exc)
    await responder.send_to(chat_id=chat_id, text=final_body)


async def _report_test_digest_failure(
    *,
    exc: BaseException,
    context_label: str,
    status_msg: Message | None,
    responder: Responder,
    chat_id: int,
    progress_lines: list[str],
) -> None:
    logger.exception(context_label)
    failed_headline = responder.l10n.sunshine.test_digest_failed.format(
        error=html.escape(str(exc)),
    )
    await _edit_or_send_profiling(
        status_msg=status_msg,
        responder=responder,
        chat_id=chat_id,
        final_body=build_progress_body(failed_headline, progress_lines),
    )


async def _run_admin_test_digest(
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
    modifier_ids: Sequence[str] | None = None,
) -> None:
    """Generates and sends a dry-run test digest to the admin with a full agent trace."""
    started_at = time.monotonic()
    header = responder.l10n.sunshine.test_digest_generating
    status_msg = await responder.send_to(chat_id=user.telegram_id, text=header)
    progress_lines: list[str] = []

    async def _on_progress(stage: str) -> None:
        elapsed = int(time.monotonic() - started_at)
        progress_lines.append(
            responder.l10n.sunshine.progress_line.format(
                elapsed_sec=elapsed,
                stage=html.escape(stage),
            )
        )
        if status_msg is None:
            return
        body = build_progress_body(header, progress_lines)
        try:
            await status_msg.edit_text(body)
        except TelegramAPIError as exc:
            logger.debug("Progress edit skipped: {}", exc)

    try:
        result = await digest_service.generate_test_digest(
            user.telegram_id,
            modifier_ids=modifier_ids,
            on_progress=_on_progress,
        )
    except (BotCoreError, SQLAlchemyError) as exc:
        await _report_test_digest_failure(
            exc=exc,
            context_label="Manual test digest failed",
            status_msg=status_msg,
            responder=responder,
            chat_id=user.telegram_id,
            progress_lines=progress_lines,
        )
        return
    except (TelegramAPIError, OSError) as exc:
        await _report_test_digest_failure(
            exc=exc,
            context_label="Manual test digest delivery failed",
            status_msg=status_msg,
            responder=responder,
            chat_id=user.telegram_id,
            progress_lines=progress_lines,
        )
        return
    except ValueError as exc:
        await _report_test_digest_failure(
            exc=exc,
            context_label="Manual test digest input failed",
            status_msg=status_msg,
            responder=responder,
            chat_id=user.telegram_id,
            progress_lines=progress_lines,
        )
        return

    final_trace = format_admin_trace_html(
        l10n=responder.l10n,
        slot_label=result.slot_label,
        is_test=True,
        base_word=result.base_word,
        display_word=result.display_word,
        word_source=result.word_source,
        trace=result.trace,
        slot_time_label=result.slot_time_label,
    )
    await _edit_or_send_profiling(
        status_msg=status_msg,
        responder=responder,
        chat_id=user.telegram_id,
        final_body=final_trace,
    )


@router.message(Command("weather"))
async def cmd_weather(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Opens the quick weather menu screen backed by DB `saved_places`."""
    _ = message
    places = await _load_saved_places(session)
    await responder.show_screen(
        responder.l10n.sunshine.weather_menu_title,
        reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "weather"))
async def cb_weather_menu(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Renders the weather menu in place."""
    _ = callback
    places = await _load_saved_places(session)
    await responder.show_screen(
        responder.l10n.sunshine.weather_menu_title,
        reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
    )


@router.callback_query(SunshineCb.filter(F.action == "weather_place"))
async def cb_weather_place(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    user: User,
    openweather_client: OpenWeatherClient,
    responder: Responder,
) -> None:
    """Fetches and renders live weather for a DB-backed `SavedPlace`."""
    _ = callback
    repo = SunshineRepository(session)
    place = await repo.get_place_by_id(callback_data.item_id)
    if place is None:
        places = await _load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.place_not_found,
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
        )
        return

    try:
        if place.lat is not None and place.lon is not None:
            snap = await openweather_client.get_by_coords(
                lat=place.lat,
                lon=place.lon,
                label=place.name,
                lang=responder.lang,
            )
        else:
            snap = await openweather_client.get_by_city(
                place.query_city or place.name,
                label=place.name,
                lang=responder.lang,
            )
    except WeatherClientError as exc:
        logger.warning("SavedPlace weather lookup failed for '{}': {}", place.name, exc)
        places = await _load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
        )
        return

    await responder.send_card(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )


@router.message(Command("places"))
async def cmd_places(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin command opening the saved-places management screen."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return
    await _render_places_manage(
        session=session,
        responder=responder,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "places_manage"))
async def cb_places_manage(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin callback opening the saved-places management screen in place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    await _render_places_manage(session=session, responder=responder)


@router.callback_query(SunshineCb.filter(F.action == "place_set_current"))
async def cb_place_set_current(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin 1-click switch of the active `is_current=True` focus location."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    repo = SunshineRepository(session)
    updated = await repo.set_current_place(callback_data.item_id)
    if updated is None:
        banner = responder.l10n.sunshine.place_not_found
    else:
        await session.commit()
        banner = responder.l10n.sunshine.place_current_set.format(
            name=html.escape(updated.name)
        )
    await _render_places_manage(
        session=session,
        responder=responder,
        banner=banner,
    )


@router.callback_query(SunshineCb.filter(F.action == "place_delete"))
async def cb_place_delete(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin callback removing a saved place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    repo = SunshineRepository(session)
    deleted = await repo.delete_place(callback_data.item_id)
    if deleted:
        await session.commit()
        banner = responder.l10n.sunshine.place_deleted
    else:
        banner = responder.l10n.sunshine.place_not_found
    await _render_places_manage(
        session=session,
        responder=responder,
        banner=banner,
    )


@router.callback_query(SunshineCb.filter(F.action == "place_add"))
async def cb_place_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    responder: Responder,
) -> None:
    """Admin callback starting the unified pin-only FSM to add a new saved place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    await state.set_state(PlaceAddState.waiting_location)
    await responder.show_screen(
        responder.l10n.sunshine.places_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@router.message(PlaceAddState.waiting_location, F.location)
async def msg_place_add_location(
    message: Message,
    state: FSMContext,
    *,
    user: User,
    openweather_client: OpenWeatherClient,
    reverse_geocoder_client: ReverseGeocoderClient,
    responder: Responder,
) -> None:
    """Reverse-geocodes a Telegram location pin into spot-to-city scale choices."""
    if not user.is_admin:
        await state.clear()
        return

    location = message.location
    if location is None:
        return

    lat = location.latitude
    lon = location.longitude
    try:
        snap = await openweather_client.get_by_coords(
            lat=lat,
            lon=lon,
            label="",
            lang=responder.lang,
        )
    except WeatherClientError:
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=place_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    levels = await reverse_geocoder_client.reverse_levels(
        lat=lat,
        lon=lon,
        lang=responder.lang,
    )
    if not levels:
        fallback_name = snap.city_name.strip() if snap.city_name.strip() else f"{lat:.4f}, {lon:.4f}"
        levels = [PlaceLevel(kind="city", label=fallback_name)]

    await state.update_data(
        place_lat=lat,
        place_lon=lon,
        place_levels=[{"kind": lvl.kind, "label": lvl.label} for lvl in levels],
    )
    await state.set_state(PlaceAddState.choosing_level)
    await responder.show_screen(
        responder.l10n.sunshine.places_choose_level,
        reply_markup=place_levels_kb(responder.l10n, levels),
        force_new=True,
    )


@router.message(PlaceAddState.waiting_location)
async def msg_place_add_non_location(
    message: Message,
    state: FSMContext,
    *,
    user: User,
    responder: Responder,
) -> None:
    """Guides the admin to attach a Telegram location pin instead of plain text."""
    _ = message
    if not user.is_admin:
        await state.clear()
        return

    await responder.show_screen(
        responder.l10n.sunshine.places_need_location,
        reply_markup=place_cancel_kb(responder.l10n),
        force_new=True,
    )


@router.callback_query(PlaceAddState.choosing_level, PlaceLevelCb.filter())
async def cb_place_pick_level(
    callback: CallbackQuery,
    callback_data: PlaceLevelCb,
    state: FSMContext,
    *,
    user: User,
    responder: Responder,
) -> None:
    """Records the chosen scale level and prompts for optional custom alias confirmation."""
    _ = callback
    if not user.is_admin:
        await state.clear()
        return

    data = await state.get_data()
    raw_levels = data.get("place_levels")
    if not isinstance(raw_levels, list) or not (0 <= callback_data.idx < len(raw_levels)):
        await state.clear()
        await responder.show_screen(
            responder.l10n.sunshine.place_not_found,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    picked = raw_levels[callback_data.idx]
    selected_name = str(picked.get("label", "")).strip() if isinstance(picked, dict) else ""
    selected_kind = str(picked.get("kind", "")).strip() if isinstance(picked, dict) else ""
    if not selected_name:
        await state.clear()
        return

    await state.update_data(
        place_selected_name=selected_name,
        place_selected_kind=selected_kind,
    )
    await state.set_state(PlaceAddState.waiting_alias)
    await responder.show_screen(
        responder.l10n.sunshine.places_alias_prompt.format(name=html.escape(selected_name)),
        reply_markup=place_alias_kb(responder.l10n, selected_name=selected_name),
    )


async def _persist_pin_place(
    *,
    state: FSMContext,
    session: AsyncSession,
    responder: Responder,
    place_name: str,
    force_new: bool,
) -> None:
    data = await state.get_data()
    raw_lat = data.get("place_lat")
    raw_lon = data.get("place_lon")
    if not isinstance(raw_lat, (int, float)) or not isinstance(raw_lon, (int, float)):
        await state.clear()
        return

    cleaned_name = " ".join(place_name.split()).strip()[:_MAX_PLACE_NAME_LEN]
    if not cleaned_name:
        return

    selected_kind = data.get("place_selected_kind")
    stored_lat = round(float(raw_lat), 2) if selected_kind == "city" else float(raw_lat)
    stored_lon = round(float(raw_lon), 2) if selected_kind == "city" else float(raw_lon)

    repo = SunshineRepository(session)
    place = await repo.add_place(
        name=cleaned_name,
        query_city=None,
        lat=stored_lat,
        lon=stored_lon,
    )
    await session.commit()
    await state.clear()
    await _render_places_manage(
        session=session,
        responder=responder,
        force_new=force_new,
        banner=responder.l10n.sunshine.place_added.format(name=html.escape(place.name)),
    )


@router.callback_query(PlaceAddState.waiting_alias, SunshineCb.filter(F.action == "place_confirm"))
async def cb_place_confirm_alias(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Persists the pinned place with the selected reverse-geocoded scale name."""
    _ = callback
    if not user.is_admin:
        await state.clear()
        return

    data = await state.get_data()
    raw_name = data.get("place_selected_name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        await state.clear()
        return
    await _persist_pin_place(
        state=state,
        session=session,
        responder=responder,
        place_name=raw_name,
        force_new=False,
    )


@router.message(PlaceAddState.waiting_alias, F.text)
async def msg_place_custom_alias(
    message: Message,
    state: FSMContext,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Persists the pinned place using the admin's custom alias text."""
    if not user.is_admin:
        await state.clear()
        return

    raw_text = message.text if message.text is not None else ""
    if not raw_text.strip():
        return
    await _persist_pin_place(
        state=state,
        session=session,
        responder=responder,
        place_name=raw_text,
        force_new=True,
    )


@router.message(Command("collection"))
async def cmd_collection(
    message: Message,
    *,
    session: AsyncSession,
    settings: Settings,
    responder: Responder,
) -> None:
    """Opens page 1 of the shared favorite digests collection."""
    _ = message
    await _render_collection_page(
        session=session,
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
    settings: Settings,
    responder: Responder,
) -> None:
    """Opens page 1 of the shared favorite digests collection in place."""
    _ = callback
    await _render_collection_page(
        session=session,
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
    settings: Settings,
    responder: Responder,
) -> None:
    """Navigates between pages of the shared favorite digests collection."""
    _ = callback
    await _render_collection_page(
        session=session,
        settings=settings,
        responder=responder,
        page=callback_data.page,
    )


@router.callback_query(SunshineCb.filter(F.action == "noop"))
async def cb_noop(callback: CallbackQuery) -> None:
    """No-op handler for read-only inline status badges (already acked by middleware)."""
    _ = callback


def _reaction_badge_text(
    reaction: DigestReaction,
    actor_raw: str,
) -> str:
    """Builds a read-only inline button label confirming the recorded 5-point rating."""
    return f"⭐ {reaction.value}/5 · {actor_raw}"


@router.callback_query(DigestReactCb.filter())
async def cb_digest_reaction(
    callback: CallbackQuery,
    callback_data: DigestReactCb,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Persists a 5-point digest rating and updates only reply_markup to preserve Rich Message blocks."""
    reaction_map: dict[str, tuple[DigestReaction, float]] = {
        DigestReaction.RATE_1.value: (DigestReaction.RATE_1, RATING_WEIGHTS["1"]),
        DigestReaction.RATE_2.value: (DigestReaction.RATE_2, RATING_WEIGHTS["2"]),
        DigestReaction.RATE_3.value: (DigestReaction.RATE_3, RATING_WEIGHTS["3"]),
        DigestReaction.RATE_4.value: (DigestReaction.RATE_4, RATING_WEIGHTS["4"]),
        DigestReaction.RATE_5.value: (DigestReaction.RATE_5, RATING_WEIGHTS["5"]),
    }
    matched = reaction_map.get(callback_data.reaction)
    if matched is None:
        return

    reaction_enum, weight = matched
    repo = SunshineRepository(session)
    digest = await repo.set_reaction(callback_data.digest_id, reaction_enum, weight)
    if digest is None:
        await responder.show_screen(
            responder.l10n.sunshine.reaction_missing,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    if reaction_enum == DigestReaction.RATE_5 and digest.display_word.strip():
        await repo.add_pet_name(
            word=digest.display_word.strip(),
            added_by=user.telegram_id,
            source="favorite",
        )
    deliveries = await repo.list_deliveries(digest.id)
    await session.commit()
    logger.info(
        "Digest rating saved: digest_id={}, word={}, rating={}, weight={}, actor={}",
        digest.id,
        digest.base_word,
        reaction_enum.value,
        weight,
        user.telegram_id,
    )
    actor_raw = user.full_name.strip() if user.full_name.strip() else (
        f"@{user.username}" if user.username else str(user.telegram_id)
    )
    badge = _reaction_badge_text(reaction_enum, actor_raw)
    if deliveries:
        for delivery in deliveries:
            delivery_l10n = responder.l10n_for(delivery.lang)
            await responder.edit_reply_markup(
                chat_id=delivery.chat_id,
                message_id=delivery.message_id,
                reply_markup=post_reaction_kb(
                    delivery_l10n,
                    is_admin=delivery.is_admin,
                    reaction_badge=badge,
                ),
                only_if_active=delivery.chat_id != user.telegram_id,
            )
    elif isinstance(callback.message, Message):
        await responder.edit_reply_markup(
            chat_id=callback.message.chat.id,
            message_id=callback.message.message_id,
            reply_markup=post_reaction_kb(
                responder.l10n,
                is_admin=user.is_admin,
                reaction_badge=badge,
            ),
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

    raw_text = command.args.strip() if command.args else ""
    if not raw_text:
        await responder.show_screen(
            responder.l10n.sunshine.note_usage,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    try:
        note = await note_service.create_note_from_text(
            session=session,
            author_telegram_id=user.telegram_id,
            raw_text=raw_text,
        )
    except LlmClientError as exc:
        logger.warning("Note parsing failed in /note: {}", exc)
        await responder.show_screen(
            responder.l10n.sunshine.note_parse_error,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    await session.commit()
    await responder.send_card(
        responder.l10n.sunshine.note_saved.format(
            summary=html.escape(note.summary),
            when=html.escape(_format_note_when(responder.l10n, note)),
        ),
        reply_markup=note_saved_kb(responder.l10n),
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


@router.callback_query(SunshineCb.filter(F.action == "notes"))
async def cb_notes_open(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Admin callback opening the active context notes screen in place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    await _render_notes_list(session=session, responder=responder)


@router.callback_query(SunshineCb.filter(F.action == "note_add"))
async def cb_note_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    responder: Responder,
) -> None:
    """Admin callback starting the button-driven FSM to add a context note."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    await state.set_state(NoteAddState.waiting_text)
    await responder.show_screen(
        responder.l10n.sunshine.note_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@router.message(NoteAddState.waiting_text, F.text)
async def msg_note_add_input(
    message: Message,
    state: FSMContext,
    *,
    session: AsyncSession,
    user: User,
    note_service: NoteService,
    responder: Responder,
) -> None:
    """Parses and persists a plain-text admin context note from `NoteAddState`."""
    if not user.is_admin:
        await state.clear()
        return

    raw_text = message.text.strip() if message.text else ""
    if not raw_text:
        await responder.show_screen(
            responder.l10n.sunshine.note_add_prompt,
            reply_markup=place_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    try:
        note = await note_service.create_note_from_text(
            session=session,
            author_telegram_id=user.telegram_id,
            raw_text=raw_text,
        )
    except LlmClientError as exc:
        logger.warning("Note parsing failed in NoteAddState: {}", exc)
        await responder.show_screen(
            responder.l10n.sunshine.note_parse_error,
            reply_markup=place_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    await session.commit()
    await state.clear()
    await responder.send_card(
        responder.l10n.sunshine.note_saved.format(
            summary=html.escape(note.summary),
            when=html.escape(_format_note_when(responder.l10n, note)),
        ),
        reply_markup=note_saved_kb(responder.l10n),
    )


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


async def _load_builder_selection(
    state: FSMContext,
    digest_service: DigestService,
) -> frozenset[str]:
    """Reads admin test-builder modifier selection from Redis FSM or initializes defaults."""
    descriptors = digest_service.registered_modifiers()
    valid_ids = {desc.id for desc in descriptors}
    data = await state.get_data()
    raw = data.get(_TEST_BUILDER_KEY)
    if isinstance(raw, list):
        selected = frozenset(item for item in raw if isinstance(item, str) and item in valid_ids)
        return selected
    defaults = frozenset(digest_service.default_test_modifier_ids())
    await state.update_data({_TEST_BUILDER_KEY: sorted(defaults)})
    return defaults


async def _render_test_builder(
    *,
    state: FSMContext,
    digest_service: DigestService,
    responder: Responder,
    force_new: bool = False,
    banner: str | None = None,
) -> None:
    """Renders the dynamic modifier checklist keyboard for admin dry-run tests."""
    selected = await _load_builder_selection(state, digest_service)
    descriptors = digest_service.registered_modifiers()
    title = responder.l10n.sunshine.test_builder_title
    body = f"{banner}\n\n{title}" if banner else title
    await responder.show_screen(
        body,
        reply_markup=test_builder_kb(
            responder.l10n,
            descriptors=descriptors,
            selected_ids=selected,
        ),
        force_new=force_new,
    )


@router.message(Command("test_digest"))
async def cmd_test_digest(
    message: Message,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin command opening the interactive modifier checklist."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return

    await _render_test_builder(
        state=state,
        digest_service=digest_service,
        responder=responder,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "test_digest"))
async def cb_test_digest_builder(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin callback opening the dynamic modifier checklist in place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    await _render_test_builder(
        state=state,
        digest_service=digest_service,
        responder=responder,
    )


@router.callback_query(TestBuilderCb.filter(F.action == "toggle"))
async def cb_test_builder_toggle(
    callback: CallbackQuery,
    callback_data: TestBuilderCb,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Toggles a single modifier checkbox in Redis FSM and updates the checklist in place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    valid_ids = {desc.id for desc in digest_service.registered_modifiers()}
    current = set(await _load_builder_selection(state, digest_service))
    mod_id = callback_data.value
    if mod_id in valid_ids:
        if mod_id in current:
            current.remove(mod_id)
        else:
            current.add(mod_id)
        await state.update_data({_TEST_BUILDER_KEY: sorted(current)})

    await _render_test_builder(
        state=state,
        digest_service=digest_service,
        responder=responder,
    )


@router.callback_query(TestBuilderCb.filter(F.action == "run"))
async def cb_test_builder_run(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Runs a dry-run test digest using the admin's checked modifier subset."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    selected = await _load_builder_selection(state, digest_service)
    if not selected:
        await _render_test_builder(
            state=state,
            digest_service=digest_service,
            responder=responder,
            banner=responder.l10n.sunshine.test_builder_empty_error,
        )
        return

    ordered = tuple(
        desc.id
        for desc in digest_service.registered_modifiers()
        if desc.id in selected
    )
    await _run_admin_test_digest(
        user=user,
        digest_service=digest_service,
        responder=responder,
        modifier_ids=ordered,
    )


@router.callback_query(TestBuilderCb.filter(F.action == "random"))
async def cb_test_builder_random(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Picks a random valid modifier combination and runs a dry-run test digest."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    random_ids = digest_service.pick_random_test_modifier_ids()
    await state.update_data({_TEST_BUILDER_KEY: sorted(random_ids)})
    await _run_admin_test_digest(
        user=user,
        digest_service=digest_service,
        responder=responder,
        modifier_ids=random_ids,
    )


@router.callback_query(WeatherPickCb.filter())
async def cb_weather_pick(
    callback: CallbackQuery,
    callback_data: WeatherPickCb,
    *,
    openweather_client: OpenWeatherClient,
    responder: Responder,
) -> None:
    """Renders live weather for a city chosen from the homonym disambiguation keyboard."""
    _ = callback
    try:
        lat = float(callback_data.lat)
        lon = float(callback_data.lon)
        snap = await openweather_client.get_by_coords(
            lat=lat,
            lon=lon,
            label="",
            lang=responder.lang,
        )
    except (ValueError, WeatherClientError):
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_card_kb(responder.l10n),
        )
        return

    await responder.send_card(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )


@router.message(StateFilter(None), F.location)
async def msg_free_location_weather(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    openweather_client: OpenWeatherClient,
    reverse_geocoder_client: ReverseGeocoderClient,
    responder: Responder,
) -> None:
    """Shows live ad-hoc weather for any Telegram location pin sent outside FSM."""
    location = message.location
    if location is None:
        return
    levels = await reverse_geocoder_client.reverse_levels(
        lat=location.latitude,
        lon=location.longitude,
        lang=responder.lang,
    )
    label = levels[0].label if levels else ""
    try:
        snap = await openweather_client.get_by_coords(
            lat=location.latitude,
            lon=location.longitude,
            label=label,
            lang=responder.lang,
        )
    except WeatherClientError as exc:
        logger.warning("Free-location weather lookup failed: {}", exc)
        places = await _load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
            force_new=True,
        )
        return

    await responder.send_card(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )



_PET_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,;\n]+")
_MAX_PET_WORD_LEN: Final[int] = 64


def _parse_pet_words(raw_text: str) -> list[str]:
    seen: set[str] = set()
    words: list[str] = []
    for chunk in _PET_SPLIT_RE.split(raw_text):
        cleaned = chunk.strip().strip("«»\"\'")
        lemma = cleaned.lower()
        if not cleaned or len(cleaned) > _MAX_PET_WORD_LEN or lemma in seen:
            continue
        seen.add(lemma)
        words.append(cleaned)
    return words


def _format_daily_plan_html(
    *,
    plan: DailyPlan,
    now_local: datetime,
    digest_service: DigestService,
    l10n: LexiconSchema,
    banner: str = "",
) -> str:
    date_label = format_russian_date(plan.plan_date)
    lines: list[str] = []
    if banner:
        lines.append(banner)
        lines.append("")
    lines.append(l10n.sunshine.daily_plan_title.format(date_label=html.escape(date_label)))
    if not plan.entries:
        lines.append("")
        lines.append(l10n.sunshine.daily_plan_empty)
        return "\n".join(lines)
    lines.append("")
    for entry in plan.entries:
        marker = "✅" if entry.run_at <= now_local else "⏳"
        mod_titles = ", ".join(digest_service.modifier_title(m) for m in entry.modifier_ids)
        lines.append(
            f"{marker} <b>{entry.run_at.strftime('%H:%M')}</b> — {html.escape(mod_titles)}"
        )
    return "\n".join(lines)


async def _render_daily_plan(
    *,
    settings: Settings,
    daily_plan_store: DailyPlanStore,
    digest_service: DigestService,
    responder: Responder,
    banner: str = "",
    force_new: bool = False,
) -> None:
    now_local = datetime.now(settings.tz)
    recent_sets = await digest_service.recent_modifier_sets()
    registered_ids = frozenset(desc.id for desc in digest_service.registered_modifiers())
    plan = await daily_plan_store.get_or_create_plan(
        plan_date=now_local.date(),
        settings=settings.digest,
        registered_ids=registered_ids,
        recent_sets=recent_sets,
    )
    body = _format_daily_plan_html(
        plan=plan,
        now_local=now_local,
        digest_service=digest_service,
        l10n=responder.l10n,
        banner=banner,
    )
    await responder.show_screen(
        body,
        reply_markup=daily_plan_kb(responder.l10n),
        force_new=force_new,
    )


@router.message(Command("plan"))
async def cmd_daily_plan(
    message: Message,
    *,
    user: User,
    settings: Settings,
    daily_plan_store: DailyPlanStore,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin command showing today's pre-planned digest schedule."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return
    await _render_daily_plan(
        settings=settings,
        daily_plan_store=daily_plan_store,
        digest_service=digest_service,
        responder=responder,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "plan"))
async def cb_daily_plan(
    callback: CallbackQuery,
    *,
    user: User,
    settings: Settings,
    daily_plan_store: DailyPlanStore,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin callback opening today's pre-planned digest schedule."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    await _render_daily_plan(
        settings=settings,
        daily_plan_store=daily_plan_store,
        digest_service=digest_service,
        responder=responder,
    )


@router.callback_query(SunshineCb.filter(F.action == "plan_reroll"))
async def cb_daily_plan_reroll(
    callback: CallbackQuery,
    *,
    user: User,
    settings: Settings,
    reroll_plan_cb: Callable[[], Awaitable[DailyPlan]],
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin callback re-rolling remaining future digests for today."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    plan = await reroll_plan_cb()
    now_local = datetime.now(settings.tz)
    body = _format_daily_plan_html(
        plan=plan,
        now_local=now_local,
        digest_service=digest_service,
        l10n=responder.l10n,
        banner=responder.l10n.sunshine.daily_plan_rerolled,
    )
    await responder.show_screen(
        body,
        reply_markup=daily_plan_kb(responder.l10n),
    )


def _format_pet_names_html(
    *,
    items: Sequence[PetName],
    space_store: NicknameSpaceStore | None,
    l10n: LexiconSchema,
    banner: str = "",
) -> str:
    lines: list[str] = []
    if banner:
        lines.append(banner)
        lines.append("")
    lines.append(l10n.sunshine.pet_names_title.format(count=len(items)))
    if not items:
        lines.append("")
        lines.append(l10n.sunshine.pet_names_empty)
        return "\n".join(lines)
    lines.append("")
    vocab = space_store.space.word_to_index if space_store is not None else {}
    for item in items:
        vec_badge = "✓" if item.lemma in vocab else "○"
        src_badge = " ⭐" if item.source == "favorite" else ""
        lines.append(f"• {vec_badge} <b>{html.escape(item.word)}</b>{src_badge}")
    return "\n".join(lines)


async def _render_pet_names(
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    banner: str = "",
    force_new: bool = False,
) -> None:
    repo = SunshineRepository(session)
    items = await repo.list_active_pet_names()
    body = _format_pet_names_html(
        items=items,
        space_store=nickname_space_store,
        l10n=responder.l10n,
        banner=banner,
    )
    await responder.show_screen(
        body,
        reply_markup=pet_names_kb(responder.l10n, items),
        force_new=force_new,
    )


async def _save_and_embed_pet_names(
    *,
    raw_text: str,
    user: User,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    embedder_client: EmbedderClient | None,
    l10n: LexiconSchema,
) -> str:
    words = _parse_pet_words(raw_text)
    if not words:
        return l10n.sunshine.pet_names_add_prompt

    repo = SunshineRepository(session)
    saved_words: list[str] = []
    for word in words:
        await repo.add_pet_name(word=word, added_by=user.telegram_id, source="manual")
        saved_words.append(word)
    await session.commit()

    embed_note = ""
    if nickname_space_store is not None and embedder_client is not None:
        vocab = nickname_space_store.space.word_to_index
        missing = [w for w in saved_words if w.lower() not in vocab]
        if missing:
            try:
                vectors = await embedder_client.embed_texts(missing)
                added_count = await nickname_space_store.append_words(missing, vectors)
                embed_note = f" (векторов добавлено в .npz: {added_count})"
            except (EmbedderError, SamplerError) as exc:
                logger.warning("On-demand pet name embedding skipped: {}", exc)
                embed_note = " (векторы будут добавлены позже: embedder недоступен)"

    return l10n.sunshine.pet_names_added.format(
        added=html.escape(", ".join(saved_words)),
        embed_note=embed_note,
    )


@router.message(Command("pet"))
async def cmd_pet_names(
    message: Message,
    command: CommandObject,
    *,
    session: AsyncSession,
    user: User,
    nickname_space_store: NicknameSpaceStore | None,
    embedder_client: EmbedderClient | None,
    responder: Responder,
) -> None:
    """Admin command listing or adding curated pet names (`/pet word1, word2`)."""
    _ = message
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
            force_new=True,
        )
        return
    raw_args = (command.args if command.args is not None else "").strip()
    banner = ""
    if raw_args:
        banner = await _save_and_embed_pet_names(
            raw_text=raw_args,
            user=user,
            session=session,
            nickname_space_store=nickname_space_store,
            embedder_client=embedder_client,
            l10n=responder.l10n,
        )
    await _render_pet_names(
        session=session,
        nickname_space_store=nickname_space_store,
        responder=responder,
        banner=banner,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "pet_names"))
async def cb_pet_names(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    user: User,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
) -> None:
    """Admin callback opening the curated pet names screen."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    await _render_pet_names(
        session=session,
        nickname_space_store=nickname_space_store,
        responder=responder,
    )


@router.callback_query(SunshineCb.filter(F.action == "pet_add"))
async def cb_pet_name_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    responder: Responder,
) -> None:
    """Enters FSM to accept one or more new pet names via chat message."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    await state.set_state(PetNameAddState.waiting_words)
    await responder.show_screen(
        responder.l10n.sunshine.pet_names_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@router.message(PetNameAddState.waiting_words, F.text)
async def msg_pet_name_add(
    message: Message,
    state: FSMContext,
    *,
    session: AsyncSession,
    user: User,
    nickname_space_store: NicknameSpaceStore | None,
    embedder_client: EmbedderClient | None,
    responder: Responder,
) -> None:
    """Saves submitted pet names, computes on-demand embeddings for OOV words, and renders list."""
    await state.clear()
    banner = await _save_and_embed_pet_names(
        raw_text=message.text or "",
        user=user,
        session=session,
        nickname_space_store=nickname_space_store,
        embedder_client=embedder_client,
        l10n=responder.l10n,
    )
    await _render_pet_names(
        session=session,
        nickname_space_store=nickname_space_store,
        responder=responder,
        banner=banner,
        force_new=True,
    )


@router.callback_query(SunshineCb.filter(F.action == "pet_del"))
async def cb_pet_name_delete(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    user: User,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
) -> None:
    """Deletes a curated pet name by ID and refreshes the screen in place."""
    _ = callback
    if not user.is_admin:
        await responder.show_screen(
            responder.l10n.errors.admin_only,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return
    repo = SunshineRepository(session)
    items = await repo.list_active_pet_names()
    target = next((item for item in items if item.id == callback_data.item_id), None)
    banner = ""
    if target is not None:
        await repo.delete_pet_name(target.word)
        await session.commit()
        banner = responder.l10n.sunshine.pet_names_deleted.format(
            word=html.escape(target.word)
        )
    await _render_pet_names(
        session=session,
        nickname_space_store=nickname_space_store,
        responder=responder,
        banner=banner,
    )


@router.message(StateFilter(None), F.text, ~F.text.startswith("/"))
async def msg_free_text_city_weather(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    openweather_client: OpenWeatherClient,
    responder: Responder,
) -> None:
    """Resolves plain-text city weather with smart homonym disambiguation."""
    city_query = (message.text if message.text is not None else "").strip()
    if not city_query:
        return

    candidates = await openweather_client.geocode_city(city_query, lang=responder.lang)
    winner, options = resolve_city_candidates(city_query, candidates)
    if options:
        await responder.show_screen(
            responder.l10n.sunshine.weather_pick_city.format(city=html.escape(city_query)),
            reply_markup=weather_pick_kb(responder.l10n, options),
            force_new=True,
        )
        return

    try:
        if winner is not None:
            snap = await openweather_client.get_by_coords(
                lat=winner.lat,
                lon=winner.lon,
                label=winner.name,
                lang=responder.lang,
            )
        else:
            snap = await openweather_client.get_by_city(city_query, lang=responder.lang)
    except WeatherNotFoundError:
        places = await _load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.weather_not_found.format(city=html.escape(city_query)),
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
            force_new=True,
        )
        return
    except WeatherClientError as exc:
        logger.warning("Free-text weather lookup failed for '{}': {}", city_query, exc)
        places = await _load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
            force_new=True,
        )
        return

    await responder.send_card(
        _format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )
