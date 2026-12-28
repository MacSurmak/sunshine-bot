"""Geophysical telemetry (NOAA Kp-index), daylight delta math, and spherical H3 world city catalog.

Responsibility:
    Enriches digests with real-world geo signals:
    1. Exact astronomical daylight change vs yesterday (`compute_daylight_delta_minutes`).
    2. Live planetary geomagnetic Kp-index from NOAA SWPC (free, no API key, fail-safe).
    3. Full open-world GeoNames (`cities500`) settlement catalog (`WorldCityCatalog`)
       indexed directly on the 3D sphere via Uber H3 hexagons (`WORLD_CITY_H3_RESOLUTION`)
       with unified least-used selection (`pick_least_used`) across hexagons, countries,
       and individual settlements using full historical DB counts.

Invariants:
    - Zero hardcoded city lists and zero flat map projections; spherical H3 cells only.
    - Zero synchronous HTTP calls; strictly reuses the shared `httpx.AsyncClient`.
    - NOAA SWPC network failures never break digest generation (returns `None`).

Dependencies:
    collections, dataclasses, datetime, gzip, http, math, pathlib, secrets, types, typing, h3, httpx, loguru.

Extension Point:
    Add future astronomical or geophysical signal helpers here.
"""

from __future__ import annotations

import gzip
import math
import secrets
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from http import HTTPStatus
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast

import h3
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
_EMPTY_COUNTS: Final[Mapping[str, int]] = MappingProxyType({})
WORLD_CITY_H3_RESOLUTION: Final[int] = 2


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


def city_h3_cell(
    lat: float,
    lon: float,
    *,
    resolution: int = WORLD_CITY_H3_RESOLUTION,
) -> str:
    """Maps spherical `(lat, lon)` coordinates directly to an H3 hexagonal cell ID."""
    return cast(str, h3.latlng_to_cell(lat, lon, resolution))


def pick_least_used[T](candidates: Sequence[T], counts: Mapping[T, int]) -> T:
    """Randomly selects among candidates with the lowest historical occurrence count."""
    if not candidates:
        msg = "pick_least_used requires at least one candidate"
        raise ValueError(msg)
    min_count = min(counts.get(item, 0) for item in candidates)
    least_used = [item for item in candidates if counts.get(item, 0) == min_count]
    return secrets.choice(least_used)


class WorldCityCatalog:
    """In-memory GeoNames settlement catalog indexed by spherical H3 hexagons."""

    def __init__(
        self,
        by_country: dict[str, tuple[WorldCity, ...]],
        *,
        h3_resolution: int = WORLD_CITY_H3_RESOLUTION,
    ) -> None:
        self._by_country: dict[str, tuple[WorldCity, ...]] = by_country
        self._countries: tuple[str, ...] = tuple(sorted(by_country.keys()))
        self._total_cities: int = sum(len(items) for items in by_country.values())
        self._h3_resolution: int = h3_resolution

        hex_buckets: dict[str, dict[str, list[WorldCity]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for country_code, cities in by_country.items():
            for city in cities:
                cell = city_h3_cell(city.lat, city.lon, resolution=h3_resolution)
                hex_buckets[cell][country_code].append(city)

        self._by_hex: dict[str, dict[str, tuple[WorldCity, ...]]] = {
            cell: {cc: tuple(items) for cc, items in cc_map.items()}
            for cell, cc_map in hex_buckets.items()
        }
        self._hex_cells: tuple[str, ...] = tuple(sorted(self._by_hex.keys()))

    @property
    def total_cities(self) -> int:
        """Total number of loaded settlements across all countries."""
        return self._total_cities

    @property
    def country_count(self) -> int:
        """Number of unique ISO-3166 country/territory codes."""
        return len(self._countries)

    @property
    def hex_count(self) -> int:
        """Number of populated spherical H3 hexagonal cells."""
        return len(self._hex_cells)

    @property
    def h3_resolution(self) -> int:
        """H3 resolution used to bucket settlements on the sphere."""
        return self._h3_resolution

    def pick_random_city(
        self,
        *,
        hex_counts: Mapping[str, int] | None = None,
        country_counts: Mapping[str, int] | None = None,
        city_counts: Mapping[str, int] | None = None,
    ) -> WorldCity:
        """Picks a least-used spherical H3 hexagon, least-used country inside it, and least-used city."""
        if not self._hex_cells:
            msg = "WorldCityCatalog is empty"
            raise ValueError(msg)

        eff_hex_counts = hex_counts if hex_counts is not None else _EMPTY_COUNTS
        eff_country_counts = country_counts if country_counts is not None else _EMPTY_COUNTS
        eff_city_counts = city_counts if city_counts is not None else _EMPTY_COUNTS

        chosen_hex = pick_least_used(self._hex_cells, eff_hex_counts)
        hex_countries = self._by_hex[chosen_hex]
        chosen_cc = pick_least_used(tuple(hex_countries.keys()), eff_country_counts)
        cities_in_bucket = hex_countries[chosen_cc]
        city_count_by_item = {
            city: eff_city_counts.get(str(city.geoname_id), 0)
            for city in cities_in_bucket
        }
        return pick_least_used(cities_in_bucket, city_count_by_item)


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
    """Async NOAA SWPC Kp-index reader reusing the bot's shared `httpx.AsyncClient`."""

    def __init__(self, http_client: httpx.AsyncClient, *, timeout_sec: float = 10.0) -> None:
        self._http = http_client
        self._timeout = timeout_sec

    async def get_latest_kp_index(self) -> float | None:
        """Returns the latest planetary Kp-index or `None` if NOAA SWPC is unavailable."""
        try:
            response = await self._http.get(_NOAA_KP_URL, timeout=self._timeout)
        except httpx.HTTPError as exc:
            logger.warning("NOAA Kp fetch failed: {}", exc)
            return None

        if response.status_code != HTTPStatus.OK:
            logger.warning("NOAA Kp returned HTTP {}", response.status_code)
            return None

        try:
            rows: JsonValue = response.json()
        except ValueError as exc:
            logger.warning("NOAA Kp JSON parse failed: {}", exc)
            return None

        return _extract_kp_from_rows(rows)


def _extract_kp_from_rows(rows: JsonValue) -> float | None:
    if not isinstance(rows, list) or len(rows) < _KP_MIN_ROWS:
        return None
    last = rows[-1]
    if not isinstance(last, list) or len(last) < _KP_MIN_ROWS:
        return None
    raw_kp = last[1]
    if not isinstance(raw_kp, (int, float, str)) or isinstance(raw_kp, bool):
        return None
    return _parse_kp_value(raw_kp)
