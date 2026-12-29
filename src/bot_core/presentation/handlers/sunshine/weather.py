"""Weather menu, saved-place forecast, and free-location weather handlers.

Responsibility:
    Presentation handlers for sunshine-bot `weather` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `weather` handlers to this module.
"""


from __future__ import annotations

from aiogram import F
from aiogram.filters import StateFilter
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.models import User
from bot_core.infrastructure.clients.nominatim import ReverseGeocoderClient
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.presentation.callbacks import (
    SunshineCb,
    WeatherPickCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    format_weather_card,
    load_saved_places,
    router,
)
from bot_core.presentation.keyboards.sunshine_kb import (
    weather_card_kb,
    weather_menu_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder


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
    places = await load_saved_places(session)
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
        places = await load_saved_places(session)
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
        places = await load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
        )
        return

    await responder.send_card(
        format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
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
        format_weather_card(responder.l10n, snap),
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
        places = await load_saved_places(session)
        await responder.show_screen(
            responder.l10n.sunshine.weather_error,
            reply_markup=weather_menu_kb(responder.l10n, places, is_admin=user.is_admin),
            force_new=True,
        )
        return

    await responder.send_card(
        format_weather_card(responder.l10n, snap),
        reply_markup=weather_card_kb(responder.l10n),
    )



