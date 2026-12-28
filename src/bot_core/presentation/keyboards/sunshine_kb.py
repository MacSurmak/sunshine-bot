"""Sunshine-bot inline keyboard builders (weather, places, digest reactions, collection, notes, test builder).

Responsibility:
    Constructs all sunshine-bot feature keyboards strictly from `LexiconSchema`,
    DB-backed `SavedPlace` records, registered `ModifierDescriptor` metadata,
    and typed `CallbackData` factories.

Invariants:
    - Zero raw `callback_data` strings.
    - Zero hardcoded modifier IDs; checklist buttons are generated dynamically
      from `ModifierRegistry.descriptors()`.
    - Pagination reuses `build_pagination_row` with `COLLECTION_PAGE_SCOPE`.

Dependencies:
    collections.abc, typing, aiogram.types, bot_core.application.pipeline.registry,
    bot_core.domain.sunshine, bot_core.infrastructure.clients.*,
    bot_core.lexicon.schema, bot_core.presentation.callbacks,
    bot_core.presentation.keyboards.paginator.

Extension Point:
    Add future sunshine-bot inline keyboards here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot_core.application.pipeline.registry import ModifierDescriptor
from bot_core.domain.sunshine import ContextNote, DigestReaction, SavedPlace, WordRating
from bot_core.infrastructure.clients.nominatim import PlaceLevel
from bot_core.infrastructure.clients.openweather import GeoCandidate
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import (
    DigestReactCb,
    MenuCb,
    PlaceLevelCb,
    SunshineCb,
    TestBuilderCb,
    WeatherPickCb,
)
from bot_core.presentation.keyboards.paginator import build_pagination_row

COLLECTION_PAGE_SCOPE: Final[str] = "collection"
NOTES_PAGE_SCOPE: Final[str] = "notes"
WORD_RATINGS_PAGE_SCOPE: Final[str] = "word_ratings"
PLACES_PAGE_SCOPE: Final[str] = "places"
_CITY_BUTTONS_PER_ROW: Final[int] = 2
_BUILDER_BUTTONS_PER_ROW: Final[int] = 2
_NOTE_BUTTON_PREVIEW_LEN: Final[int] = 28


def weather_menu_kb(
    l10n: LexiconSchema,
    places: list[SavedPlace],
    *,
    is_admin: bool = False,
) -> InlineKeyboardMarkup:
    """Builds quick-select weather buttons dynamically from DB `saved_places`."""
    rows: list[list[InlineKeyboardButton]] = []
    city_row: list[InlineKeyboardButton] = []
    for place in places:
        prefix = "📍" if place.is_current else "🌆"
        btn = InlineKeyboardButton(
            text=f"{prefix} {place.name}",
            callback_data=SunshineCb(action="weather_place", item_id=place.id).pack(),
        )
        if place.is_current and not rows:
            rows.append([btn])
            continue
        city_row.append(btn)
        if len(city_row) == _CITY_BUTTONS_PER_ROW:
            rows.append(city_row)
            city_row = []
    if city_row:
        rows.append(city_row)

    if is_admin:
        rows.append(
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_manage_places,
                    callback_data=SunshineCb(action="places_manage").pack(),
                )
            ]
        )

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def places_manage_kb(
    l10n: LexiconSchema,
    places: Sequence[SavedPlace],
    *,
    page: int = 1,
    total_pages: int = 1,
) -> InlineKeyboardMarkup:
    """Paginated admin keyboard for switching active location, adding, or deleting places."""
    rows: list[list[InlineKeyboardButton]] = []
    for place in places:
        marker = "📍" if place.is_current else "⚪"
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{marker} {place.name}",
                    callback_data=SunshineCb(
                        action="place_set_current",
                        item_id=place.id,
                        page=page,
                    ).pack(),
                ),
                InlineKeyboardButton(
                    text="🗑",
                    callback_data=SunshineCb(
                        action="place_delete",
                        item_id=place.id,
                        page=page,
                    ).pack(),
                ),
            ]
        )

    page_row = build_pagination_row(
        scope=PLACES_PAGE_SCOPE,
        page=page,
        total_pages=total_pages,
    )
    if page_row:
        rows.append(page_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_place_add,
                callback_data=SunshineCb(action="place_add").pack(),
            )
        ]
    )
    rows.append(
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


def test_digest_entry_row(l10n: LexiconSchema) -> list[InlineKeyboardButton]:
    """Reusable admin row opening the interactive modifier checklist test builder."""
    return [
        InlineKeyboardButton(
            text=l10n.sunshine.btn_test_digest,
            callback_data=SunshineCb(action="test_digest").pack(),
        )
    ]


_RATING_CHOICES: Final[tuple[DigestReaction, ...]] = (
    DigestReaction.RATE_1,
    DigestReaction.RATE_2,
    DigestReaction.RATE_3,
    DigestReaction.RATE_4,
    DigestReaction.RATE_5,
)


def digest_reaction_kb(
    l10n: LexiconSchema,
    *,
    digest_id: int,
    is_admin: bool = False,
) -> InlineKeyboardMarkup:
    """Five-point rating buttons (`1`..`5`) plus quick nav and admin test builder entry."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=choice.value,
                callback_data=DigestReactCb(
                    digest_id=digest_id,
                    reaction=choice.value,
                ).pack(),
            )
            for choice in _RATING_CHOICES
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
        rows.append(test_digest_entry_row(l10n))
    return InlineKeyboardMarkup(inline_keyboard=rows)


def plain_digest_kb(
    l10n: LexiconSchema,
    *,
    is_admin: bool = False,
) -> InlineKeyboardMarkup:
    """Navigation keyboard below a delivered digest without nickname rating buttons."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_weather,
                callback_data=SunshineCb(action="weather").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            ),
        ]
    ]
    if is_admin:
        rows.append(test_digest_entry_row(l10n))
    return InlineKeyboardMarkup(inline_keyboard=rows)


def test_digest_result_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Keyboard below a dry-run admin test digest (no DB reaction buttons)."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            test_digest_entry_row(l10n),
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
    )


def test_builder_kb(
    l10n: LexiconSchema,
    *,
    descriptors: Sequence[ModifierDescriptor],
    selected_ids: frozenset[str],
) -> InlineKeyboardMarkup:
    """Dynamic admin modifier checklist keyboard with toggle, run, and random-set buttons."""
    rows: list[list[InlineKeyboardButton]] = []
    current_row: list[InlineKeyboardButton] = []
    for desc in descriptors:
        prefix = "✅" if desc.id in selected_ids else "⬜"
        current_row.append(
            InlineKeyboardButton(
                text=f"{prefix} {desc.title_ru}",
                callback_data=TestBuilderCb(action="toggle", value=desc.id).pack(),
            )
        )
        if len(current_row) == _BUILDER_BUTTONS_PER_ROW:
            rows.append(current_row)
            current_row = []
    if current_row:
        rows.append(current_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_test_builder_run,
                callback_data=TestBuilderCb(action="run").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.sunshine.btn_test_builder_random,
                callback_data=TestBuilderCb(action="random").pack(),
            ),
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def post_reaction_kb(
    l10n: LexiconSchema,
    *,
    is_admin: bool,
    reaction_badge: str | None = None,
) -> InlineKeyboardMarkup:
    """Navigation keyboard shown after reacting to a digest without touching Rich Message content."""
    rows: list[list[InlineKeyboardButton]] = []
    if reaction_badge:
        rows.append(
            [
                InlineKeyboardButton(
                    text=reaction_badge,
                    callback_data=SunshineCb(action="noop").pack(),
                )
            ]
        )
    if is_admin:
        rows.append(test_digest_entry_row(l10n))
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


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


def _truncate_label(text: str, max_len: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def notes_kb(
    l10n: LexiconSchema,
    notes: Sequence[ContextNote],
    *,
    page: int = 1,
    total_pages: int = 1,
) -> InlineKeyboardMarkup:
    """Paginated admin keyboard with one clean row per active context note."""
    rows: list[list[InlineKeyboardButton]] = []
    for note in notes:
        prefix = l10n.sunshine.btn_note_done.format(id=note.id)
        preview = _truncate_label(note.summary, _NOTE_BUTTON_PREVIEW_LEN)
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{prefix} · {preview}",
                    callback_data=SunshineCb(
                        action="note_done",
                        item_id=note.id,
                        page=page,
                    ).pack(),
                )
            ]
        )

    page_row = build_pagination_row(
        scope=NOTES_PAGE_SCOPE,
        page=page,
        total_pages=total_pages,
    )
    if page_row:
        rows.append(page_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_note_add,
                callback_data=SunshineCb(action="note_add").pack(),
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_back_main,
                callback_data=MenuCb(action="main").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def note_saved_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Navigation keyboard shown below a preserved note-saved confirmation card."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_note_add,
                    callback_data=SunshineCb(action="note_add").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_notes,
                    callback_data=SunshineCb(action="notes").pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_back_main,
                    callback_data=MenuCb(action="main").pack(),
                )
            ],
        ]
    )


def place_cancel_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Cancel button keyboard for the saved-place addition FSM."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_cancel,
                    callback_data=MenuCb(action="cancel").pack(),
                )
            ]
        ]
    )


def _level_icon(kind: str) -> str:
    if kind == "spot":
        return "📍"
    if kind == "district":
        return "🏘"
    return "🏙"


def place_levels_kb(
    l10n: LexiconSchema,
    levels: list[PlaceLevel],
) -> InlineKeyboardMarkup:
    """Builds scale-level selection buttons (spot -> district -> city) for a location pin."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"{_level_icon(level.kind)} {level.label}",
                callback_data=PlaceLevelCb(idx=idx).pack(),
            )
        ]
        for idx, level in enumerate(levels)
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.common.btn_cancel,
                callback_data=MenuCb(action="cancel").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def place_alias_kb(
    l10n: LexiconSchema,
    *,
    selected_name: str,
) -> InlineKeyboardMarkup:
    """Confirm default name or cancel while waiting for an optional custom place alias."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_place_confirm.format(name=selected_name),
                    callback_data=SunshineCb(action="place_confirm").pack(),
                )
            ],
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_cancel,
                    callback_data=MenuCb(action="cancel").pack(),
                )
            ],
        ]
    )


def weather_pick_kb(
    l10n: LexiconSchema,
    candidates: list[GeoCandidate],
) -> InlineKeyboardMarkup:
    """Disambiguation buttons for homonymous cities in free-text weather search."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"📍 {cand.display_label()}",
                callback_data=WeatherPickCb(
                    lat=f"{cand.lat:.4f}",
                    lon=f"{cand.lon:.4f}",
                ).pack(),
            )
        ]
        for cand in candidates
    ]
    rows.append(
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
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_sunshine_rows(l10n: LexiconSchema) -> list[list[InlineKeyboardButton]]:
    """Admin dashboard rows for daily plan, pet names, and test digest builder."""
    return [
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_daily_plan,
                callback_data=SunshineCb(action="plan").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.sunshine.btn_word_ratings,
                callback_data=SunshineCb(action="word_ratings").pack(),
            ),
        ],
        test_digest_entry_row(l10n),
    ]


def daily_plan_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Admin keyboard for viewing and rerolling today's pre-planned digest schedule."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_daily_plan_reroll,
                    callback_data=SunshineCb(action="plan_reroll").pack(),
                )
            ],
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_back_main,
                    callback_data=MenuCb(action="main").pack(),
                )
            ],
        ]
    )


def word_ratings_kb(
    l10n: LexiconSchema,
    items: Sequence[WordRating],
    *,
    page: int = 1,
    total_pages: int = 1,
    vocab: Mapping[str, int] | None = None,
    pending_lemmas: frozenset[str] = frozenset(),
) -> InlineKeyboardMarkup:
    """Paginated admin keyboard with one clean delete row per rated word."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_word_rating_add,
                callback_data=SunshineCb(action="word_add").pack(),
            )
        ]
    ]
    for item in items:
        if vocab is not None and item.lemma in vocab:
            badge = " ✓"
        elif item.lemma in pending_lemmas:
            badge = " ⏳"
        else:
            badge = ""
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🗑 {item.word} ({item.rating}★){badge}",
                    callback_data=SunshineCb(
                        action="word_del",
                        item_id=item.id,
                        page=page,
                    ).pack(),
                )
            ]
        )
    page_row = build_pagination_row(
        scope=WORD_RATINGS_PAGE_SCOPE,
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
