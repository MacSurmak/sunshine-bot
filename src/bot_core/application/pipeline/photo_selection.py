"""Perceptual dHash computation and chronological multi-photo day selection for Immich.

Responsibility:
    Selects a visually diverse chronological subset of up to 5 photographs from
    one chosen calendar day so Rich Message slideshows capture the full arc of
    the day without near-duplicate burst shots.

Invariants:
    - All Pillow decoding/resizing is pure and synchronous; callers invoke
      `deduplicate_by_dhash_async` to offload CPU work via `asyncio.to_thread`.
    - Returned photos are strictly ordered chronologically by capture time.
    - Zero `Any`, zero `object`, zero module-level mutable state.

Dependencies:
    asyncio, collections.abc, datetime, io, typing, loguru, PIL.Image,
    bot_core.infrastructure.clients.immich.

Extension Point:
    Adjust `_DEFAULT_MIN_HAMMING` or add EXIF orientation/blur scoring here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import datetime
from io import BytesIO
from typing import Final

from loguru import logger
from PIL import Image, UnidentifiedImageError

from bot_core.infrastructure.clients.immich import ImmichAsset

_DHASH_WIDTH: Final[int] = 9
_DHASH_HEIGHT: Final[int] = 8
_DEFAULT_MAX_CANDIDATES: Final[int] = 12
_DEFAULT_MAX_SELECTED: Final[int] = 5
_DEFAULT_MIN_HAMMING: Final[int] = 10


def compute_dhash(image_bytes: bytes) -> int:
    """Computes a 64-bit horizontal difference hash (dHash) from raw image bytes."""
    with Image.open(BytesIO(image_bytes)) as img:
        gray = img.convert("L").resize(
            (_DHASH_WIDTH, _DHASH_HEIGHT),
            Image.Resampling.LANCZOS,
        )
        pixels: bytes = gray.tobytes()

    bits = 0
    for row in range(_DHASH_HEIGHT):
        row_offset = row * _DHASH_WIDTH
        for col in range(_DHASH_HEIGHT):
            left = pixels[row_offset + col]
            right = pixels[row_offset + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Returns the bitwise Hamming distance between two 64-bit dHash integers."""
    return (hash_a ^ hash_b).bit_count()


def _sort_key(asset: ImmichAsset) -> tuple[bool, datetime, str]:
    if asset.shot_at is None:
        return (True, datetime.max, asset.asset_id)
    return (False, asset.shot_at.replace(tzinfo=None), asset.asset_id)


def select_spread_day_candidates(
    same_day_assets: Sequence[ImmichAsset],
    *,
    max_candidates: int = _DEFAULT_MAX_CANDIDATES,
) -> tuple[ImmichAsset, ...]:
    """Picks up to `max_candidates` same-day photos evenly spread in chronological order."""
    ordered = sorted(same_day_assets, key=_sort_key)
    if not ordered or max_candidates <= 0:
        return ()
    if len(ordered) <= max_candidates:
        return tuple(ordered)
    if max_candidates == 1:
        return (ordered[len(ordered) // 2],)

    step = (len(ordered) - 1) / (max_candidates - 1)
    picked: list[ImmichAsset] = []
    used_indices: set[int] = set()
    for i in range(max_candidates):
        idx = max(0, min(len(ordered) - 1, round(i * step)))
        if idx not in used_indices:
            used_indices.add(idx)
            picked.append(ordered[idx])
    return tuple(picked)


def deduplicate_by_dhash(
    downloaded: Sequence[tuple[ImmichAsset, bytes]],
    *,
    max_selected: int = _DEFAULT_MAX_SELECTED,
    min_hamming: int = _DEFAULT_MIN_HAMMING,
) -> tuple[tuple[ImmichAsset, bytes], ...]:
    """Greedily selects up to `max_selected` visually distinct photos in chronological order."""
    if not downloaded or max_selected <= 0:
        return ()

    selected: list[tuple[ImmichAsset, bytes]] = []
    selected_hashes: list[int] = []

    for asset, raw_bytes in downloaded:
        try:
            digest = compute_dhash(raw_bytes)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("Skipping undecodable Immich asset {}: {}", asset.asset_id, exc)
            if not selected:
                selected.append((asset, raw_bytes))
            continue

        if all(hamming_distance(digest, prev) >= min_hamming for prev in selected_hashes):
            selected.append((asset, raw_bytes))
            selected_hashes.append(digest)
            if len(selected) >= max_selected:
                break

    if not selected:
        return (downloaded[0],)
    selected.sort(key=lambda pair: _sort_key(pair[0]))
    return tuple(selected)


async def deduplicate_by_dhash_async(
    downloaded: Sequence[tuple[ImmichAsset, bytes]],
    *,
    max_selected: int = _DEFAULT_MAX_SELECTED,
    min_hamming: int = _DEFAULT_MIN_HAMMING,
) -> tuple[tuple[ImmichAsset, bytes], ...]:
    """Runs `deduplicate_by_dhash` off the asyncio event loop via `asyncio.to_thread`."""
    return await asyncio.to_thread(
        deduplicate_by_dhash,
        downloaded,
        max_selected=max_selected,
        min_hamming=min_hamming,
    )
