"""Admin saved-places management and live reverse-geocoding FSM handlers.

Responsibility:
    Presentation handlers for sunshine-bot `places` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `places` handlers to this module.
"""


from __future__ import annotations

import html
from typing import Final

from aiogram import F
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.formatting import (
    JsonValue,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.presentation.callbacks import (
    PageCb,
    PlaceLevelCb,
    SunshineCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    admin_router,
    load_saved_places,
)
from bot_core.presentation.keyboards.common_kb import back_to_main_kb
from bot_core.presentation.keyboards.paginator import (
    paginate_sequence,
)
from bot_core.presentation.keyboards.sunshine_kb import (
    PLACES_PAGE_SCOPE,
    place_alias_kb,
    place_cancel_kb,
    place_levels_kb,
    places_manage_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.states import PlaceAddState

_PLACES_PAGE_SIZE: Final[int] = 5
_MAX_PLACE_NAME_LEN: Final[int] = 64

async def _render_places_manage(
    *,
    session: AsyncSession,
    responder: Responder,
    page: int = 1,
    force_new: bool = False,
    banner: str | None = None,
) -> None:
    """Renders a paginated admin saved-places management screen."""
    places = await load_saved_places(session)
    page_slice = paginate_sequence(places, page=page, page_size=_PLACES_PAGE_SIZE)
    title = responder.l10n.sunshine.places_title.format(count=page_slice.total_items)
    text = f"{banner}\n\n{title}" if banner else title
    await responder.show_screen(
        text,
        reply_markup=places_manage_kb(
            responder.l10n,
            page_slice.items,
            page=page_slice.page,
            total_pages=page_slice.total_pages,
        ),
        force_new=force_new,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "places_manage"))
async def cb_places_manage(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Admin callback opening the saved-places management screen in place."""
    _ = callback
    await _render_places_manage(session=session, responder=responder, page=1)


@admin_router.callback_query(PageCb.filter(F.scope == PLACES_PAGE_SCOPE))
async def cb_places_page(
    callback: CallbackQuery,
    callback_data: PageCb,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Navigates between pages of the admin saved-places list."""
    _ = callback
    await _render_places_manage(session=session, responder=responder, page=callback_data.page)


@admin_router.callback_query(SunshineCb.filter(F.action == "place_set_current"))
async def cb_place_set_current(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Admin 1-click switch of the active `is_current=True` focus location."""
    _ = callback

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
        page=callback_data.page,
        banner=banner,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "place_delete"))
async def cb_place_delete(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Admin callback removing a saved place."""
    _ = callback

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
        page=callback_data.page,
        banner=banner,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "place_add"))
async def cb_place_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    responder: Responder,
) -> None:
    """Admin callback starting the unified pin-only FSM to add a new saved place."""
    _ = callback

    await state.set_state(PlaceAddState.waiting_location)
    await responder.show_screen(
        responder.l10n.sunshine.places_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@admin_router.message(PlaceAddState.waiting_location, F.location)
async def msg_place_add_location(
    message: Message,
    state: FSMContext,
    *,
    openweather_client: OpenWeatherClient,
    reverse_geocoder_client: ReverseGeocoderClient,
    responder: Responder,
) -> None:
    """Reverse-geocodes a Telegram location pin into spot-to-city scale choices."""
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


@admin_router.message(PlaceAddState.waiting_location)
async def msg_place_add_non_location(
    message: Message,
    state: FSMContext,
    *,
    responder: Responder,
) -> None:
    """Guides the admin to attach a Telegram location pin instead of plain text."""
    _ = message
    await responder.show_screen(
        responder.l10n.sunshine.places_need_location,
        reply_markup=place_cancel_kb(responder.l10n),
        force_new=True,
    )


@admin_router.callback_query(PlaceAddState.choosing_level, PlaceLevelCb.filter())
async def cb_place_pick_level(
    callback: CallbackQuery,
    callback_data: PlaceLevelCb,
    state: FSMContext,
    *,
    responder: Responder,
) -> None:
    """Records the chosen scale level and prompts for optional custom alias confirmation."""
    _ = callback
    data = await state.get_data()
    raw_levels: JsonValue = data.get("place_levels")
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


@admin_router.callback_query(PlaceAddState.waiting_alias, SunshineCb.filter(F.action == "place_confirm"))
async def cb_place_confirm_alias(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Persists the pinned place with the selected reverse-geocoded scale name."""
    _ = callback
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


@admin_router.message(PlaceAddState.waiting_alias, F.text)
async def msg_place_custom_alias(
    message: Message,
    state: FSMContext,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Persists the pinned place using the admin's custom alias text."""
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


