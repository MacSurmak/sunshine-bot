"""Sunshine-bot inline keyboard builders (weather, digest reactions, collection, notes).

Responsibility:
    Constructs all sunshine-bot feature keyboards strictly from `LexiconSchema`,
    `Settings.weather`, and typed `CallbackData` factories.

Invariants:
    - Zero raw `callback_data` strings.
    - Pagination reuses `build_pagination_row` with `COLLECTION_PAGE_SCOPE`.

Dependencies:
    typing, aiogram.types, bot_core.config.settings, bot_core.domain.sunshine,
    bot_core.lexicon.schema, bot_core.presentation.callbacks,
    bot_core.presentation.keyboards.paginator.

Extension Point:
    Add Phase 2 saved-places / map / photo-memory keyboards here.
"""

from __future__ import annotations

from typing import Final

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot_core.config.settings import WeatherSettings
from bot_core.domain.sunshine import ContextNote, DigestReaction
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import DigestReactCb, MenuCb, SunshineCb
from bot_core.presentation.keyboards.paginator import build_pagination_row

COLLECTION_PAGE_SCOPE: Final[str] = "collection"
_CITY_BUTTONS_PER_ROW: Final[int] = 2
_NOTE_BUTTONS_PER_ROW: Final[int] = 3


def weather_menu_kb(
    l10n: LexiconSchema,
    weather_cfg: WeatherSettings,
) -> InlineKeyboardMarkup:
    """Builds quick-select weather buttons for Home coords + configured extra cities."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"📍 {weather_cfg.home.label}",
                callback_data=SunshineCb(action="weather_home").pack(),
            )
        ]
    ]
    city_row: list[InlineKeyboardButton] = []
    for idx, city in enumerate(weather_cfg.extra_cities):
        city_row.append(
            InlineKeyboardButton(
                text=f"🌆 {city.label}",
                callback_data=SunshineCb(action="weather_city", item_id=idx).pack(),
            )
        )
        if len(city_row) == _CITY_BUTTONS_PER_ROW:
            rows.append(city_row)
            city_row = []
    if city_row:
        rows.append(city_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def weather_card_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Navigation keyboard shown below a rendered weather card."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_back_weather,
                    callback_data=SunshineCb(action="weather").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.common.btn_back_main,
                    callback_data=MenuCb(action="main").pack(),
                ),
            ]
        ]
    )


def digest_reaction_kb(
    l10n: LexiconSchema,
    *,
    digest_id: int,
    is_admin: bool = False,
) -> InlineKeyboardMarkup:
    """Reaction buttons (`heart`, `laugh`, `dislike`) plus quick nav and admin next-test button."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_react_heart,
                callback_data=DigestReactCb(
                    digest_id=digest_id,
                    reaction=DigestReaction.HEART.value,
                ).pack(),
            ),
            InlineKeyboardButton(
                text=l10n.sunshine.btn_react_laugh,
                callback_data=DigestReactCb(
                    digest_id=digest_id,
                    reaction=DigestReaction.LAUGH.value,
                ).pack(),
            ),
            InlineKeyboardButton(
                text=l10n.sunshine.btn_react_dislike,
                callback_data=DigestReactCb(
                    digest_id=digest_id,
                    reaction=DigestReaction.DISLIKE.value,
                ).pack(),
            ),
        ],
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_weather,
                callback_data=SunshineCb(action="weather").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            ),
        ],
    ]
    if is_admin:
        rows.append(
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_test_digest_next,
                    callback_data=SunshineCb(action="test_digest").pack(),
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def post_reaction_kb(l10n: LexiconSchema, *, is_admin: bool) -> InlineKeyboardMarkup:
    """Navigation keyboard shown after reacting to a digest (with 1-click next test for admins)."""
    row: list[InlineKeyboardButton] = []
    if is_admin:
        row.append(
            InlineKeyboardButton(
                text=l10n.sunshine.btn_test_digest_next,
                callback_data=SunshineCb(action="test_digest").pack(),
            )
        )
    row.append(
        InlineKeyboardButton(
            text=l10n.common.btn_back_main,
            callback_data=MenuCb(action="main").pack(),
        )
    )
    return InlineKeyboardMarkup(inline_keyboard=[row])


def collection_kb(
    l10n: LexiconSchema,
    *,
    page: int,
    total_pages: int,
) -> InlineKeyboardMarkup:
    """Paginated keyboard for the favorite digests collection."""
    rows: list[list[InlineKeyboardButton]] = []
    page_row = build_pagination_row(
        scope=COLLECTION_PAGE_SCOPE,
        page=page,
        total_pages=total_pages,
    )
    if page_row:
        rows.append(page_row)
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def notes_kb(l10n: LexiconSchema, notes: list[ContextNote]) -> InlineKeyboardMarkup:
    """Admin keyboard listing one-tap done buttons for active context notes."""
    rows: list[list[InlineKeyboardButton]] = []
    current_row: list[InlineKeyboardButton] = []
    for note in notes:
        current_row.append(
            InlineKeyboardButton(
                text=l10n.sunshine.btn_note_done.format(id=note.id),
                callback_data=SunshineCb(action="note_done", item_id=note.id).pack(),
            )
        )
        if len(current_row) == _NOTE_BUTTONS_PER_ROW:
            rows.append(current_row)
            current_row = []
    if current_row:
        rows.append(current_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)
