"""Strongly typed aiogram CallbackData factories for all inline buttons.

Responsibility:
    Replaces fragile manual string splitting (`callback.data.split(":")`) with
    validated Pydantic-backed `CallbackData` subclasses.

Invariants:
    - Zero raw `callback_data="foo:bar"` strings in keyboard builders or handlers.
    - Keep prefixes short (2-4 chars) to stay well under Telegram's 64-byte callback limit.

Dependencies:
    aiogram.filters.callback_data.CallbackData.

Extension Point:
    Declare new `CallbackData` subclasses for project-specific interactive flows.
"""

from __future__ import annotations

from aiogram.filters.callback_data import CallbackData


class MenuCb(CallbackData, prefix="mn"):
    """Main navigation actions (main, help, lang, cancel)."""

    action: str


class LangCb(CallbackData, prefix="lg"):
    """Interface language selection callback."""

    code: str


class AdminCb(CallbackData, prefix="ad"):
    """Admin panel navigation and action callbacks."""

    action: str
    page: int = 1
    target_id: int = 0


class PageCb(CallbackData, prefix="pg"):
    """Generic pagination callback reusable across any list screen."""

    scope: str
    page: int


class SunshineCb(CallbackData, prefix="sn"):
    """Sunshine-bot navigation and action callbacks (weather, notes, word ratings, daily plan)."""

    action: str
    item_id: int = 0
    page: int = 1


class DigestReactCb(CallbackData, prefix="dr"):
    """User reaction callback attached to a delivered digest."""

    digest_id: int
    reaction: str


class PlaceLevelCb(CallbackData, prefix="pl"):
    """Selects a reverse-geocoded geographic scale level (spot, district, city)."""

    idx: int


class WeatherPickCb(CallbackData, prefix="wp"):
    """Disambiguates a free-text city weather query by exact rounded coordinates."""

    lat: str
    lon: str


class TestBuilderCb(CallbackData, prefix="tb"):
    """Interactive admin test-digest modifier checklist actions (toggle, run, random)."""

    action: str
    value: str = ""
