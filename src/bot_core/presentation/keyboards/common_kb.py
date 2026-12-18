"""Core user navigation inline keyboard builders.

Responsibility:
    Builds the main menu (including sunshine-bot feature buttons and 1-click admin
    test digest button), language selector, and back-to-main inline keyboards
    strictly from `LexiconSchema` and typed `CallbackData`.

Invariants:
    - Zero raw strings; every label is sourced from `LexiconSchema`.

Dependencies:
    aiogram.types, bot_core.lexicon.schema, bot_core.presentation.callbacks.

Extension Point:
    Add Phase 2 top-level feature buttons (e.g. saved places, map, photo memory)
    to `main_menu_kb`.
"""

from __future__ import annotations

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import AdminCb, LangCb, MenuCb, SunshineCb


def main_menu_kb(l10n: LexiconSchema, *, is_admin: bool) -> InlineKeyboardMarkup:
    """Builds the main menu inline keyboard, optionally showing admin tools."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=l10n.sunshine.btn_weather,
                callback_data=SunshineCb(action="weather").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.sunshine.btn_collection,
                callback_data=SunshineCb(action="collection").pack(),
            ),
        ],
        [
            InlineKeyboardButton(
                text=l10n.common.btn_help,
                callback_data=MenuCb(action="help").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.common.btn_lang,
                callback_data=MenuCb(action="lang").pack(),
            ),
        ],
    ]
    if is_admin:
        rows.append(
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_places,
                    callback_data=SunshineCb(action="places_manage").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_notes,
                    callback_data=SunshineCb(action="notes").pack(),
                ),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_test_digest,
                    callback_data=SunshineCb(action="test_digest").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.common.btn_admin,
                    callback_data=AdminCb(action="panel").pack(),
                ),
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def language_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Builds the RU/EN language selector keyboard with Back button."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_lang_ru,
                    callback_data=LangCb(code="ru").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.common.btn_lang_en,
                    callback_data=LangCb(code="en").pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_back_main,
                    callback_data=MenuCb(action="main").pack(),
                ),
            ],
        ]
    )


def back_to_main_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Builds a single-button return keyboard to the main menu."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_back_main,
                    callback_data=MenuCb(action="main").pack(),
                ),
            ]
        ]
    )
