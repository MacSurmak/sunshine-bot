"""Shared routers and helper utilities for sunshine-bot handlers.

Responsibility:
    Holds the shared `router` and `admin_router` (guarded by `IsAdminFilter`)
    plus reusable weather/note formatting and typing-indicator helpers.

Invariants:
    - All admin-only callbacks and FSM handlers attach to `admin_router`.
    - Zero hardcoded UI strings (strictly `responder.l10n`).

Dependencies:
    aiogram, sqlalchemy, bot_core.domain.*, bot_core.infrastructure.*, bot_core.presentation.*.

Extension Point:
    Add shared sunshine handler helpers used by multiple sub-modules here.
"""


from __future__ import annotations

import html
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Final

from aiogram import Router
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.formatting import (
    format_signed_int,
)
from bot_core.domain.sunshine import ContextNote, SavedPlace
from bot_core.infrastructure.clients.openweather import (
    WeatherSnapshot,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.filters import IsAdminFilter
from bot_core.presentation.messaging.typing import typing_indicator

router: Final[Router] = Router(name="sunshine")
admin_router: Final[Router] = Router(name="sunshine_admin")

admin_router.message.filter(IsAdminFilter())
admin_router.callback_query.filter(IsAdminFilter())
router.include_router(admin_router)

@asynccontextmanager
async def typing_while_busy(message: Message) -> AsyncGenerator[None]:
    """Keeps native Telegram `typing` status alive while LLM or embedder work runs."""
    bot = message.bot
    if bot is None:
        yield
        return
    async with typing_indicator(bot=bot, chat_id=message.chat.id):
        yield
_NOTES_PAGE_SIZE: Final[int] = 5
_WORD_RATINGS_PAGE_SIZE: Final[int] = 6
_PLACES_PAGE_SIZE: Final[int] = 5
_MAX_PLACE_NAME_LEN: Final[int] = 64
_TEST_BUILDER_KEY: Final[str] = "test_builder_selected"


def resolve_wind_advice(l10n: LexiconSchema, wind_key: str) -> str:
    """Maps normalized wind advice key to the localized `botRW_weather.py` text."""
    mapping = {
        "calm": l10n.sunshine.weather_wind_calm,
        "breezy": l10n.sunshine.weather_wind_breezy,
        "strong": l10n.sunshine.weather_wind_strong,
        "storm": l10n.sunshine.weather_wind_storm,
    }
    return mapping.get(wind_key, l10n.sunshine.weather_wind_calm)


def format_weather_card(l10n: LexiconSchema, snap: WeatherSnapshot) -> str:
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
        wind_advice=resolve_wind_advice(l10n, snap.wind_advice_key),
        humidity=snap.humidity_pct,
        daylight_line=daylight_line,
    )


def format_note_when(l10n: LexiconSchema, note: ContextNote) -> str:
    """Formats optional note event date/time into a readable string."""
    parts: list[str] = []
    if note.event_date is not None:
        parts.append(note.event_date.strftime("%d.%m.%Y"))
    if note.event_time is not None:
        parts.append(note.event_time.strftime("%H:%M"))
    return " ".join(parts) if parts else l10n.sunshine.note_when_none




async def load_saved_places(session: AsyncSession) -> list[SavedPlace]:
    """Returns DB-backed `saved_places` ordered with the current location first."""
    repo = SunshineRepository(session)
    return await repo.list_places()

