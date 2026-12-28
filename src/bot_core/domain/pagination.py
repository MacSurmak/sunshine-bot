"""Pure pagination math and immutable page slice primitives (SSOT).

Responsibility:
    Provides the single source of truth for clamping 1-indexed page numbers,
    computing SQL offsets (`compute_page_bounds`), and slicing sequences
    (`paginate_sequence`) across both infrastructure repositories and presentation
    keyboards without violating layer dependency boundaries.

Invariants:
    - Pure deterministic stdlib-only functions with zero side effects.
    - Clamps page navigation strictly to `[1, total_pages]` and validates `page_size > 0`.

Dependencies:
    collections.abc, dataclasses, math.

Extension Point:
    Add cursor-based pagination primitives here if large datasets require keyset paging.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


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
