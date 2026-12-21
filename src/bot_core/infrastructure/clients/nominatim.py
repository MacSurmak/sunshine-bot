"""Async OpenStreetMap Nominatim reverse-geocoding client for hierarchical place levels.

Responsibility:
    Resolves WGS84 coordinates into a clean, deduplicated scale hierarchy from the
    nearest meaningful object/spot up to the city level (and enclosing municipality
    or county when the settlement is a small village/hamlet without a major city),
    reusable for both pin-based saved-place onboarding and Phase 2 photo memories.

Invariants:
    - Zero synchronous HTTP calls; uses the shared managed `httpx.AsyncClient`.
    - Always sends an explicit identifying `User-Agent` per Nominatim usage policy.
    - Fail-safe: network or parse failures return an empty list so callers degrade cleanly.

Dependencies:
    dataclasses, http, typing, httpx, loguru.

Extension Point:
    Reuse `reverse_levels()` in Phase 2A (`immich_memory`) to describe EXIF photo spots.
"""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Final

import httpx
from loguru import logger

_NOMINATIM_REVERSE_URL: Final[str] = "https://nominatim.openstreetmap.org/reverse"
_NOMINATIM_USER_AGENT: Final[str] = "sunshine-bot/1.0 (+https://github.com/MacSurmak/sunshine-bot)"
_MAX_LABEL_LEN: Final[int] = 64

_SPOT_ADDRESS_KEYS: Final[tuple[str, ...]] = (
    "amenity",
    "building",
    "university",
    "college",
    "park",
    "leisure",
    "tourism",
    "historic",
    "neighbourhood",
    "quarter",
    "residential",
)
_DISTRICT_ADDRESS_KEYS: Final[tuple[str, ...]] = (
    "suburb",
    "city_district",
    "borough",
    "district",
)
_MAJOR_CITY_ADDRESS_KEYS: Final[tuple[str, ...]] = (
    "city",
    "town",
)
_SMALL_SETTLEMENT_ADDRESS_KEYS: Final[tuple[str, ...]] = (
    "village",
    "hamlet",
    "isolated_dwelling",
)
_AREA_ADDRESS_KEYS: Final[tuple[str, ...]] = (
    "municipality",
    "county",
    "state_district",
    "state",
)


@dataclass(frozen=True, slots=True)
class PlaceLevel:
    """Single deduplicated geographic scale option extracted from OSM Nominatim."""

    kind: str
    label: str


def _clean_label(value: str) -> str:
    cleaned = " ".join(value.split()).strip()
    if len(cleaned) > _MAX_LABEL_LEN:
        return cleaned[:_MAX_LABEL_LEN].rstrip()
    return cleaned


def _first_address_value(
    address: dict[str, str],
    keys: tuple[str, ...],
) -> str | None:
    for key in keys:
        raw = address.get(key)
        if raw is not None:
            cleaned = _clean_label(raw)
            if cleaned:
                return cleaned
    return None


def _is_meaningful_spot_name(name: str) -> bool:
    stripped = name.strip()
    if not stripped:
        return False
    return any(ch.isalpha() for ch in stripped)


def _extract_levels_from_payload(payload: dict[str, str | dict[str, str]]) -> list[PlaceLevel]:
    raw_address = payload.get("address")
    address: dict[str, str] = {}
    if isinstance(raw_address, dict):
        for k, v in raw_address.items():
            if isinstance(k, str) and isinstance(v, str):
                address[k] = v

    raw_name = payload.get("name")
    top_name = _clean_label(raw_name) if isinstance(raw_name, str) else ""
    spot_label = (
        top_name
        if _is_meaningful_spot_name(top_name)
        else _first_address_value(address, _SPOT_ADDRESS_KEYS)
    )
    district_label = _first_address_value(address, _DISTRICT_ADDRESS_KEYS)
    major_city_label = _first_address_value(address, _MAJOR_CITY_ADDRESS_KEYS)
    small_settlement_label = _first_address_value(address, _SMALL_SETTLEMENT_ADDRESS_KEYS)
    area_label = (
        None
        if major_city_label is not None
        else _first_address_value(address, _AREA_ADDRESS_KEYS)
    )
    city_label = (
        major_city_label
        if major_city_label is not None
        else (
            small_settlement_label
            if small_settlement_label is not None
            else area_label
        )
    )

    candidates: list[tuple[str, str | None]] = [
        ("spot", spot_label),
        ("district", district_label),
        ("city", city_label),
    ]
    if major_city_label is None and small_settlement_label is not None and area_label is not None:
        candidates.append(("area", area_label))

    levels: list[PlaceLevel] = []
    seen: set[str] = set()
    for kind, label in candidates:
        if label is None:
            continue
        key = label.casefold()
        if key in seen:
            continue
        seen.add(key)
        levels.append(PlaceLevel(kind=kind, label=label))
    return levels


class ReverseGeocoderClient:
    """Fail-safe OSM Nominatim reverse-geocoding client returning spot-to-city scale levels."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        timeout_sec: float = 6.0,
    ) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec

    async def reverse_levels(
        self,
        *,
        lat: float,
        lon: float,
        lang: str = "ru",
    ) -> list[PlaceLevel]:
        """Returns deduplicated geographic scale options from nearest spot up to city."""
        params: dict[str, str | float | int] = {
            "format": "jsonv2",
            "lat": lat,
            "lon": lon,
            "zoom": 18,
            "addressdetails": 1,
            "accept-language": lang,
        }
        try:
            response = await self._http.get(
                _NOMINATIM_REVERSE_URL,
                params=params,
                headers={"User-Agent": _NOMINATIM_USER_AGENT},
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            logger.warning(
                "Nominatim reverse geocoding failed for ({}, {}): {}: {}",
                lat,
                lon,
                type(exc).__name__,
                exc,
            )
            return []

        if response.status_code != HTTPStatus.OK:
            logger.warning(
                "Nominatim reverse geocoding returned HTTP {} for ({}, {})",
                response.status_code,
                lat,
                lon,
            )
            return []
        try:
            payload = response.json()
        except ValueError as exc:
            logger.warning("Nominatim reverse geocoding JSON parse failed: {}", exc)
            return []
        if not isinstance(payload, dict):
            return []
        return _extract_levels_from_payload(payload)
