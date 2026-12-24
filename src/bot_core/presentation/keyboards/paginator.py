"""Reusable inline keyboard pagination math and row builder (SSOT).

Responsibility:
    Provides the single source of truth for slicing lists into clamped pages
    (`compute_page_bounds`, `paginate_sequence`) and constructing consistent
    `⬅️ | page/total | ➡️` inline button rows backed by typed `PageCb`.

Invariants:
    - Returns an empty button list when `total_pages <= 1` (no clutter for single-page lists).
    - Clamps page navigation strictly to `[1, total_pages]`.
    - Zero duplicated `math.ceil` / offset / clamp math across feature handlers.

Dependencies:
    collections.abc, dataclasses, math, aiogram.types, bot_core.presentation.callbacks.

Extension Point:
    Pass any unique `scope` string (e.g. `"notes"`, `"pet_names"`, `"places"`)
    and handle `PageCb.filter(F.scope == "...")` in your feature router.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from aiogram.types import InlineKeyboardButton

from bot_core.presentation.callbacks import PageCb


@dataclass(frozen=True)
class PageSlice[T]:
    """Clamped page slice plus normalized pagination metadata."""

    items: tuple[T, ...]
    page: int
    total_pages: int
    total_items: int


def compute_page_bounds(
    total_items: int,
    *,
    page: int,
    page_size: int,
) -> tuple[int, int, int]:
    """Returns `(clamped_page, total_pages, offset)` for any positive `page_size`."""
    if page_size <= 0:
        msg = "page_size must be positive"
        raise ValueError(msg)
    total_pages = max(1, math.ceil(max(0, total_items) / page_size))
    clamped_page = min(max(1, page), total_pages)
    offset = (clamped_page - 1) * page_size
    return clamped_page, total_pages, offset


def paginate_sequence[T](
    items: Sequence[T],
    *,
    page: int,
    page_size: int,
) -> PageSlice[T]:
    """Slices an in-memory sequence into a clamped `PageSlice`."""
    total_items = len(items)
    clamped_page, total_pages, offset = compute_page_bounds(
        total_items,
        page=page,
        page_size=page_size,
    )
    window = tuple(items[offset : offset + page_size])
    return PageSlice(
        items=window,
        page=clamped_page,
        total_pages=total_pages,
        total_items=total_items,
    )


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
