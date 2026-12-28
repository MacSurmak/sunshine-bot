"""Geophysical telemetry (NOAA Kp-index), daylight delta math, and GeoNames world city catalog.

Responsibility:
    Enriches morning digests with cartographer-friendly real-world geo signals:
    1. Exact astronomical daylight change vs yesterday (`compute_daylight_delta_minutes`).
    2. Live planetary geomagnetic Kp-index from NOAA SWPC (free, no API key, fail-safe).
    3. Full open-world GeoNames (`cities500`) settlement catalog (`WorldCityCatalog`)
       with country-stratified cryptographic random selection so small settlements in
       Africa, South America, Oceania, or Siberia appear as often as megacities.

Invariants:
    - Zero hardcoded city lists; loads all settlements dynamically from `world_cities.tsv.gz`.
    - Zero synchronous HTTP calls; strictly reuses the shared `httpx.AsyncClient`.
    - NOAA SWPC network failures never break digest generation (returns `None`).

Dependencies:
    collections, dataclasses, datetime, gzip, http, math, pathlib, secrets, typing, httpx, loguru.

Extension Point:
    Add future astronomical or geophysical signal helpers here.
"""

from __future__ import annotations

import gzip
import math
import secrets
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from http import HTTPStatus
from pathlib import Path
from typing import Final

import httpx
from loguru import logger

from bot_core.domain.formatting import JsonValue

_NOAA_KP_URL: Final[str] = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
_SOLAR_ZENITH_RAD: Final[float] = math.radians(90.833)
_MINUTES_PER_DAY: Final[float] = 1440.0
_DAYS_PER_YEAR: Final[float] = 365.0
_KP_MIN_ROWS: Final[int] = 2
_KP_STORM_THRESHOLD: Final[float] = 5.0
_KP_UNSETTLED_THRESHOLD: Final[float] = 4.0
_TSV_MIN_COLS: Final[int] = 7
_HIGHLAND_ELEVATION_M: Final[int] = 1800
_ARCTIC_LAT_DEG: Final[float] = 60.0
_NORTH_TEMPERATE_LAT_DEG: Final[float] = 35.0
_TROPICAL_LAT_DEG: Final[float] = 20.0
_GULF_STREAM_MIN_LON: Final[float] = -25.0
_GULF_STREAM_MAX_LON: Final[float] = 32.0


@dataclass(frozen=True)
class WorldCity:
    """Single GeoNames settlement or polar station loaded into `WorldCityCatalog`."""

    geoname_id: int
    name: str
    country_code: str
    lat: float
    lon: float
    population: int
    elevation_m: int | None


ANTARCTIC_POLAR_STATIONS: Final[tuple[WorldCity, ...]] = (
    WorldCity(9000001, "Vostok Station", "AQ", -78.4645, 106.8373, 15, 3488),
    WorldCity(9000002, "McMurdo Station", "AQ", -77.8419, 166.6863, 250, 10),
    WorldCity(9000003, "Amundsen-Scott South Pole", "AQ", -89.99, 0.0, 45, 2835),
    WorldCity(9000004, "Mirny Station", "AQ", -66.5528, 93.0094, 40, 35),
    WorldCity(9000005, "Bellingshausen Station", "AQ", -62.1981, -58.9606, 25, 16),
    WorldCity(9000006, "Troll Station", "AQ", -72.0114, 2.535, 12, 1270),
    WorldCity(9000007, "Rothera Research Station", "AQ", -67.5681, -68.125, 30, 4),
)


class ClimateZone(StrEnum):
    """7 balanced geographic/climatic stratification buckets separating cold poles from Nordic coasts."""

    POLAR_COLD = "polar_cold"
    NORDIC_MARITIME = "nordic_maritime"
    HIGHLAND = "highland"
    NORTH_TEMPERATE = "north_temperate"
    SUBTROPICAL = "subtropical"
    TROPICAL = "tropical"
    SOUTHERN = "southern"


def classify_climate_zone(city: WorldCity) -> ClimateZone:
    """Assigns a settlement to one of 7 balanced geographic/climatic buckets."""
    if city.country_code == "AQ" or city.lat <= -_ARCTIC_LAT_DEG:
        zone = ClimateZone.POLAR_COLD
    elif city.lat >= _ARCTIC_LAT_DEG:
        zone = (
            ClimateZone.NORDIC_MARITIME
            if _GULF_STREAM_MIN_LON <= city.lon <= _GULF_STREAM_MAX_LON
            else ClimateZone.POLAR_COLD
        )
    elif city.elevation_m is not None and city.elevation_m >= _HIGHLAND_ELEVATION_M:
        zone = ClimateZone.HIGHLAND
    elif city.lat >= _NORTH_TEMPERATE_LAT_DEG:
        zone = ClimateZone.NORTH_TEMPERATE
    elif city.lat >= _TROPICAL_LAT_DEG:
        zone = ClimateZone.SUBTROPICAL
    elif city.lat <= -_TROPICAL_LAT_DEG:
        zone = ClimateZone.SOUTHERN
    else:
        zone = ClimateZone.TROPICAL
    return zone


class WorldCityCatalog:
    """In-memory GeoNames settlement catalog with 7-zone climate & country stratification."""

    def __init__(self, by_country: dict[str, tuple[WorldCity, ...]]) -> None:
        self._by_country: dict[str, tuple[WorldCity, ...]] = by_country
        self._countries: tuple[str, ...] = tuple(sorted(by_country.keys()))
        self._total_cities: int = sum(len(items) for items in by_country.values())

        zone_buckets: dict[ClimateZone, dict[str, list[WorldCity]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for country_code, cities in by_country.items():
            for city in cities:
                zone_buckets[classify_climate_zone(city)][country_code].append(city)

        self._by_zone: dict[ClimateZone, dict[str, tuple[WorldCity, ...]]] = {
            zone: {cc: tuple(items) for cc, items in cc_map.items()}
            for zone, cc_map in zone_buckets.items()
        }
        self._zones: tuple[ClimateZone, ...] = tuple(sorted(self._by_zone.keys()))

    @property
    def total_cities(self) -> int:
        """Total number of loaded settlements across all countries."""
        return self._total_cities

    @property
    def country_count(self) -> int:
        """Number of unique ISO-3166 country/territory codes."""
        return len(self._countries)

    @property
    def zone_count(self) -> int:
        """Number of populated geographic/climatic buckets."""
        return len(self._zones)

    def pick_random_city(
        self,
        *,
        exclude_zones: frozenset[ClimateZone] = frozenset(),
        exclude_countries: frozenset[str] = frozenset(),
    ) -> WorldCity:
        """Selects a balanced climate zone, then a country, then a settlement inside it."""
        if not self._zones:
            msg = "WorldCityCatalog is empty"
            raise ValueError(msg)

        eligible_zones = tuple(z for z in self._zones if z not in exclude_zones)
        chosen_zone = secrets.choice(eligible_zones if eligible_zones else self._zones)

        zone_countries = self._by_zone[chosen_zone]
        all_zone_cc = tuple(zone_countries.keys())
        eligible_cc = tuple(cc for cc in all_zone_cc if cc not in exclude_countries)
        chosen_cc = secrets.choice(eligible_cc if eligible_cc else all_zone_cc)
        return secrets.choice(zone_countries[chosen_cc])


def _parse_optional_int(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def load_world_city_catalog(
    path: Path,
    *,
    include_polar_stations: bool = False,
) -> WorldCityCatalog:
    """Loads a gzipped TSV of GeoNames cities (`gid, name, cc, lat, lon, pop, elev`)."""
    grouped: dict[str, list[WorldCity]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < _TSV_MIN_COLS:
                continue
            try:
                city = WorldCity(
                    geoname_id=int(parts[0]),
                    name=parts[1],
                    country_code=parts[2],
                    lat=float(parts[3]),
                    lon=float(parts[4]),
                    population=int(parts[5]),
                    elevation_m=_parse_optional_int(parts[6]),
                )
            except ValueError:
                continue
            if city.name and city.country_code:
                grouped[city.country_code].append(city)

    if include_polar_stations and "AQ" not in grouped:
        grouped["AQ"].extend(ANTARCTIC_POLAR_STATIONS)
    if not grouped:
        msg = f"No valid settlements found in '{path}'"
        raise ValueError(msg)
    return WorldCityCatalog({cc: tuple(items) for cc, items in grouped.items()})


def _daylight_minutes(lat: float, target_date: date) -> float:
    """Approximates astronomical daylight duration in minutes for a latitude and date."""
    day_of_year = target_date.timetuple().tm_yday
    declination = math.radians(
        23.44 * math.sin(2.0 * math.pi * (day_of_year - 81) / _DAYS_PER_YEAR)
    )
    lat_rad = math.radians(max(-89.9, min(89.9, lat)))
    cos_hour_angle = (
        math.cos(_SOLAR_ZENITH_RAD) - math.sin(lat_rad) * math.sin(declination)
    ) / (math.cos(lat_rad) * math.cos(declination))

    if cos_hour_angle <= -1.0:
        return _MINUTES_PER_DAY
    if cos_hour_angle >= 1.0:
        return 0.0
    hour_angle_rad = math.acos(cos_hour_angle)
    return 2.0 * math.degrees(hour_angle_rad) * 4.0


def compute_daylight_delta_minutes(lat: float, target_date: date) -> int:
    """Returns rounded change in daylight minutes compared to the previous day."""
    today_min = _daylight_minutes(lat, target_date)
    yesterday_min = _daylight_minutes(lat, target_date - timedelta(days=1))
    return round(today_min - yesterday_min)


def describe_kp_index(kp: float) -> str:
    """Formats a human-readable Russian geomagnetic summary for NOAA Kp-index."""
    if kp >= _KP_STORM_THRESHOLD:
        return f"Kp {kp:.1f} (магнитная буря — возможны полярные сияния на севере)"
    if kp >= _KP_UNSETTLED_THRESHOLD:
        return f"Kp {kp:.1f} (возмущённая магнитосфера, повышенный шанс сияния в северных широтах)"
    return f"Kp {kp:.1f} (спокойная магнитосфера)"


def _parse_kp_value(raw: int | float | str) -> float | None:
    try:
        return float(raw)
    except ValueError:
        return None


class GeoTelemetryClient:
    """Async client for free NOAA SWPC planetary geomagnetic Kp-index."""

    def __init__(self, http_client: httpx.AsyncClient, *, timeout_sec: float = 5.0) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec

    async def get_latest_kp_index(self) -> float | None:
        """Fetches the latest 3-hour planetary Kp-index from NOAA SWPC (fail-safe None)."""
        try:
            response = await self._http.get(_NOAA_KP_URL, timeout=self._timeout_sec)
        except httpx.HTTPError as exc:
            logger.warning("NOAA Kp-index fetch failed: {}: {}", type(exc).__name__, exc)
            return None

        if response.status_code != HTTPStatus.OK:
            logger.warning("NOAA Kp-index returned HTTP {}", response.status_code)
            return None

        try:
            payload: JsonValue = response.json()
        except ValueError as exc:
            logger.warning("NOAA Kp-index JSON parse failed: {}", exc)
            return None

        raw_val: int | float | str | None = None
        if isinstance(payload, list) and len(payload) >= _KP_MIN_ROWS:
            last_row = payload[-1]
            if isinstance(last_row, list) and len(last_row) >= _KP_MIN_ROWS:
                candidate = last_row[1]
                if isinstance(candidate, (int, float, str)):
                    raw_val = candidate
            elif isinstance(last_row, dict) and "Kp" in last_row:
                candidate = last_row["Kp"]
                if isinstance(candidate, (int, float, str)):
                    raw_val = candidate
        return _parse_kp_value(raw_val) if raw_val is not None else None
