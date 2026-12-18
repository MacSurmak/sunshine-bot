"""Async Immich REST API client for Phase 2A shared-album photo memories.

Responsibility:
    Queries a configured Immich shared album via paginated
    `POST /api/search/metadata` (Immich 2.x/3.x canonical endpoint),
    filters out non-image assets, extracts EXIF capture date, GPS coordinates,
    city/country, and description, and downloads Telegram-ready JPEG previews
    (`thumbnail?size=preview`).

Invariants:
    - Zero synchronous HTTP calls; strictly reuses the injected `httpx.AsyncClient`.
    - API key is transmitted strictly via the `x-api-key` header and never logged.
    - Pagination enforces both a `seen_pages` cycle guard and a bounded page cap
      (`_MAX_SEARCH_PAGES`) so malformed or looping `nextPage` tokens never hang.
    - Fail-fast on any HTTP error, invalid JSON, malformed `nextPage` token,
      or malformed response schema.
    - Downloads enforce Telegram's 10 MB photo cap so oversized payloads never
      reach `sendPhoto`.

Dependencies:
    dataclasses, datetime, http, math, typing, urllib.parse, httpx, loguru,
    pydantic, bot_core.domain.exceptions.

Extension Point:
    Add smart-search or multi-album helpers here if multiple albums are added.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from http import HTTPStatus
from typing import Final
from urllib.parse import quote

import httpx
from loguru import logger
from pydantic import SecretStr

from bot_core.domain.exceptions import BotCoreError

type _JsonScalar = str | int | float | bool | None
type _JsonValue = _JsonScalar | list[_JsonValue] | dict[str, _JsonValue]

_MAX_TELEGRAM_PHOTO_BYTES: Final[int] = 10 * 1024 * 1024
_IMAGE_ASSET_TYPE: Final[str] = "IMAGE"
_SEARCH_PAGE_SIZE: Final[int] = 1000
_MAX_SEARCH_PAGES: Final[int] = 20
_MAX_LAT: Final[float] = 90.0
_MAX_LON: Final[float] = 180.0


class ImmichClientError(BotCoreError):
    """Raised when Immich REST API returns an error or invalid payload."""


@dataclass(frozen=True, slots=True)
class ImmichAsset:
    """Normalized metadata for one image asset in a shared Immich album."""

    asset_id: str
    shot_date: date | None
    lat: float | None
    lon: float | None
    exif_city: str
    exif_country: str
    description: str


def _parse_iso_date(raw: _JsonValue) -> date | None:
    """Parses an ISO-8601 timestamp or date string into a calendar `date`."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return datetime.fromisoformat(cleaned).date()
    except ValueError:
        try:
            return date.fromisoformat(cleaned[:10])
        except ValueError:
            return None


def _parse_float(raw: _JsonValue) -> float | None:
    """Safely extracts a finite float coordinate from a JSON field."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    return None


def _parse_next_page(raw: _JsonValue, *, page: int) -> int | None:
    """Parses Immich's `assets.nextPage` token (`str | int | None`), failing fast on garbage."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        msg = f"Immich search response has invalid boolean 'assets.nextPage' on page {page}"
        raise ImmichClientError(msg)
    if isinstance(raw, int):
        if raw <= 0:
            msg = f"Immich search response has non-positive 'assets.nextPage' ({raw}) on page {page}"
            raise ImmichClientError(msg)
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        try:
            parsed = int(cleaned)
        except ValueError as exc:
            msg = f"Immich search response has non-numeric 'assets.nextPage' ({cleaned!r}) on page {page}"
            raise ImmichClientError(msg) from exc
        if parsed <= 0:
            msg = f"Immich search response has non-positive 'assets.nextPage' ({parsed}) on page {page}"
            raise ImmichClientError(msg)
        return parsed
    msg = f"Immich search response has unsupported 'assets.nextPage' type on page {page}"
    raise ImmichClientError(msg)


def _clean_str(raw: _JsonValue) -> str:
    """Extracts a stripped non-empty string or returns empty string."""
    if not isinstance(raw, str):
        return ""
    return " ".join(raw.split()).strip()


def _parse_asset(raw: _JsonValue) -> ImmichAsset | None:
    """Converts a raw Immich asset dict into `ImmichAsset`, skipping non-images."""
    if not isinstance(raw, dict):
        return None
    if raw.get("type") != _IMAGE_ASSET_TYPE:
        return None
    asset_id = _clean_str(raw.get("id"))
    if not asset_id:
        return None

    exif_raw = raw.get("exifInfo")
    exif: dict[str, _JsonValue] = exif_raw if isinstance(exif_raw, dict) else {}

    shot_date = (
        _parse_iso_date(exif.get("dateTimeOriginal"))
        or _parse_iso_date(raw.get("localDateTime"))
        or _parse_iso_date(raw.get("fileCreatedAt"))
    )
    lat = _parse_float(exif.get("latitude"))
    lon = _parse_float(exif.get("longitude"))
    if (
        lat is None
        or lon is None
        or not (-_MAX_LAT <= lat <= _MAX_LAT)
        or not (-_MAX_LON <= lon <= _MAX_LON)
        or (lat == 0.0 and lon == 0.0)
    ):
        lat = None
        lon = None

    return ImmichAsset(
        asset_id=asset_id,
        shot_date=shot_date,
        lat=lat,
        lon=lon,
        exif_city=_clean_str(exif.get("city")),
        exif_country=_clean_str(exif.get("country")),
        description=_clean_str(exif.get("description")),
    )


class ImmichClient:
    """Fail-fast async client for Immich shared album inspection and preview download."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        base_url: str,
        api_key: SecretStr,
        timeout_sec: float = 15.0,
    ) -> None:
        self._http = http_client
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_sec

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key.get_secret_value(),
            "Accept": "application/json",
        }

    async def _fetch_search_page(
        self,
        album_id: str,
        *,
        page: int,
    ) -> tuple[list[_JsonValue], int | None]:
        """Fetches one page of album image metadata via `POST /api/search/metadata`."""
        url = f"{self._base_url}/api/search/metadata"
        body: dict[str, _JsonValue] = {
            "albumIds": [album_id],
            "type": _IMAGE_ASSET_TYPE,
            "withExif": True,
            "size": _SEARCH_PAGE_SIZE,
            "page": page,
        }
        try:
            response = await self._http.post(
                url,
                json=body,
                headers=self._headers(),
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            msg = f"Immich album search failed on page {page}: {exc}"
            raise ImmichClientError(msg) from exc

        if response.status_code != HTTPStatus.OK:
            msg = f"Immich album search returned HTTP {response.status_code} on page {page}"
            raise ImmichClientError(msg)

        try:
            payload: _JsonValue = response.json()
        except ValueError as exc:
            msg = f"Immich album search response is not valid JSON on page {page}: {exc}"
            raise ImmichClientError(msg) from exc

        if not isinstance(payload, dict):
            msg = f"Immich album search response must be a JSON object on page {page}"
            raise ImmichClientError(msg)

        assets_obj = payload.get("assets")
        if not isinstance(assets_obj, dict):
            msg = f"Immich album search response missing 'assets' object on page {page}"
            raise ImmichClientError(msg)

        raw_items = assets_obj.get("items")
        if not isinstance(raw_items, list):
            msg = f"Immich album search response missing 'assets.items' list on page {page}"
            raise ImmichClientError(msg)

        return raw_items, _parse_next_page(assets_obj.get("nextPage"), page=page)

    async def list_album_images(self, album_id: str) -> tuple[ImmichAsset, ...]:
        """Returns all deduplicated image assets across all pages of `album_id`."""
        assets: list[ImmichAsset] = []
        seen_ids: set[str] = set()
        seen_pages: set[int] = set()
        current_page: int | None = 1

        while current_page is not None:
            if len(seen_pages) >= _MAX_SEARCH_PAGES:
                logger.warning(
                    "Immich album '{}' reached pagination cap ({} pages, {} images)",
                    album_id,
                    _MAX_SEARCH_PAGES,
                    len(assets),
                )
                break
            if current_page in seen_pages:
                logger.warning(
                    "Immich album '{}' returned repeating nextPage={}; stopping pagination",
                    album_id,
                    current_page,
                )
                break
            seen_pages.add(current_page)
            raw_items, next_page = await self._fetch_search_page(album_id, page=current_page)
            for item in raw_items:
                parsed = _parse_asset(item)
                if parsed is not None and parsed.asset_id not in seen_ids:
                    seen_ids.add(parsed.asset_id)
                    assets.append(parsed)
            if not raw_items:
                break
            current_page = next_page

        return tuple(assets)

    async def download_preview(self, asset_id: str) -> bytes:
        """Downloads a Telegram-compatible JPEG preview for `asset_id`."""
        url = f"{self._base_url}/api/assets/{quote(asset_id, safe='')}/thumbnail"
        headers = {"x-api-key": self._api_key.get_secret_value()}
        try:
            response = await self._http.get(
                url,
                params={"size": "preview"},
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            msg = f"Immich preview download failed: {exc}"
            raise ImmichClientError(msg) from exc

        if response.status_code != HTTPStatus.OK:
            msg = f"Immich preview download returned HTTP {response.status_code}"
            raise ImmichClientError(msg)

        data = response.content
        if not data:
            msg = f"Immich preview for asset '{asset_id}' is empty"
            raise ImmichClientError(msg)
        if len(data) > _MAX_TELEGRAM_PHOTO_BYTES:
            msg = f"Immich preview for asset '{asset_id}' exceeds 10 MB Telegram photo limit"
            raise ImmichClientError(msg)
        return data
