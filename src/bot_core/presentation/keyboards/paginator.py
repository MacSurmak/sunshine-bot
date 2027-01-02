"""Reusable inline keyboard pagination row builder backed by domain pagination SSOT.

Responsibility:
    Re-exports `PageSlice`, `compute_page_bounds`, and `paginate_sequence` from
    `bot_core.domain.pagination` and constructs consistent `⬅️ | page/total | ➡️`
    inline button rows backed by typed `PageCb`.

Invariants:
    - Returns an empty button list when `total_pages <= 1` (no clutter for single-page lists).
    - Clamps page navigation strictly to `[1, total_pages]`.
    - Zero duplicated `math.ceil` / offset / clamp math across feature handlers.

Dependencies:
    aiogram.types, bot_core.domain.pagination, bot_core.presentation.callbacks.

Extension Point:
    Pass any unique `scope` string (e.g. `"notes"`, `"word_overrides"`, `"places"`) and handle
    `PageCb.filter(F.scope == "...")` in your feature router.
"""

from __future__ import annotations

from typing import Final

from aiogram.types import InlineKeyboardButton

from bot_core.domain.pagination import PageSlice, compute_page_bounds, paginate_sequence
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


__all__: Final[tuple[str, ...]] = (
    "PageSlice",
    "build_pagination_row",
    "compute_page_bounds",
    "paginate_sequence",
)
