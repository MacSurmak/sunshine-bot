"""Reusable inline keyboard pagination row builder.

Responsibility:
    Constructs a consistent `⬅️ | page/total | ➡️` inline button row backed by
    typed `PageCb` callbacks so pagination is never copy-pasted across features.

Invariants:
    - Returns an empty list when `total_pages <= 1` (no clutter for single-page lists).
    - Clamps page navigation strictly to `[1, total_pages]`.

Dependencies:
    aiogram.types, bot_core.presentation.callbacks.

Extension Point:
    Pass any unique `scope` string (e.g. `"admin_users"`, `"nicknames"`) and handle
    `PageCb.filter(F.scope == "...")` in your feature router.
"""

from __future__ import annotations

from aiogram.types import InlineKeyboardButton

from bot_core.presentation.callbacks import PageCb


def build_pagination_row(
    *,
    scope: str,
    page: int,
    total_pages: int,
) -> list[InlineKeyboardButton]:
    """Builds a single inline pagination row (`⬅️`, `page/total`, `➡️`)."""
    if total_pages <= 1:
        return []

    buttons: list[InlineKeyboardButton] = []
    if page > 1:
        buttons.append(
            InlineKeyboardButton(
                text="⬅️",
                callback_data=PageCb(scope=scope, page=page - 1).pack(),
            )
        )
    buttons.append(
        InlineKeyboardButton(
            text=f"{page}/{total_pages}",
            callback_data=PageCb(scope=scope, page=page).pack(),
        )
    )
    if page < total_pages:
        buttons.append(
            InlineKeyboardButton(
                text="➡️",
                callback_data=PageCb(scope=scope, page=page + 1).pack(),
            )
        )
    return buttons
