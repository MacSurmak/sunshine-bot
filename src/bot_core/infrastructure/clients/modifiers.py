"""External Open-Meteo Archive client for 30-year climate normals and historical day weather.

Responsibility:
    Provides fail-safe async access to numerical meteorological archives that an LLM
    cannot look up via web search:
    1. `ClimateAnomalyClient.get_temperature_anomaly`: computes today's temperature
       anomaly relative to the 30-year WMO climatological normal (1991-2020) via
       Open-Meteo Archive API (free, no API key), with per-instance bounded memoization.
    2. `ClimateAnomalyClient.fetch_day_weather`: retrieves historical daily weather
       for a past Immich photo date and coordinate.

Invariants:
    - Zero synchronous HTTP calls; strictly reuses the injected `httpx.AsyncClient`.
    - Zero module-level mutable state (`NO-GLOBAL-MUTABLE-STATE`).
    - All upstream network or payload failures are logged at WARNING level so
      degraded modifiers are always visible in production logs.

Dependencies:
    dataclasses, datetime, http, statistics, typing, httpx, loguru.

Extension Point:
    Add future numerical/geophysical archive clients (e.g. Cartopy/OSM data sources)
    in dedicated modules under `bot_core/infrastructure/clients/`.
"""

from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass
from datetime import date, timedelta
from http import HTTPStatus
from typing import Final

import httpx
from loguru import logger

from bot_core.domain.formatting import format_climate_comparison, format_temp_c

type _JsonScalar = str | int | float | bool | None
type _JsonValue = _JsonScalar | list[_JsonValue] | dict[str, _JsonValue]

_OPEN_METEO_ARCHIVE_URL: Final[str] = "https://archive-api.open-meteo.com/v1/archive"
_CLIMATE_START_YEAR: Final[int] = 1991
_CLIMATE_END_YEAR: Final[int] = 2020
_CLIMATE_WINDOW_DAYS: Final[int] = 3
_CLIMATE_MIN_SAMPLES: Final[int] = 10
_CLIMATE_CACHE_MAX_ENTRIES: Final[int] = 64
_CLIMATE_DEFAULT_TIMEOUT_SEC: Final[float] = 25.0
_CLIMATE_MAX_CONCURRENCY: Final[int] = 2
_CLIMATE_MAX_ATTEMPTS: Final[int] = 2
_CLIMATE_RETRY_BACKOFF_SEC: Final[float] = 0.5
_DAYS_PER_NON_LEAP_YEAR: Final[int] = 365
_FEB_MONTH: Final[int] = 2
_LEAP_DAY: Final[int] = 29
_NON_LEAP_FEB_DAY: Final[int] = 28


@dataclass(frozen=True)
class ClimateAnomalySnapshot:
    """Comparison of current temperature against the 30-year WMO climatological normal."""

    normal_temp_c: float
    current_temp_c: float
    delta_c: float
    sample_days: int
    period_label: str

    def to_fact_line(self, location_label: str) -> str:
        """Formats a concise Russian factual line for the LLM context."""
        comparison = format_climate_comparison(self.delta_c)
        return (
            f"Климатическая норма для «{location_label}» ({self.period_label}): "
            f"среднесуточная норма {format_temp_c(self.normal_temp_c, decimals=1)}; "
            f"факт/прогноз {format_temp_c(self.current_temp_c, decimals=0)} ({comparison})"
        )


@dataclass(frozen=True)
class HistoricalDayWeather:
    """Historical daily weather summary for a specific past date and coordinate."""

    target_date: date
    temp_mean_c: float
    temp_max_c: float | None
    temp_min_c: float | None
    precipitation_mm: float | None

    def to_russian_summary(self) -> str:
        """Formats concise Russian historical weather metrics for LLM context."""
        parts: list[str] = [f"средняя {format_temp_c(self.temp_mean_c, decimals=1)}"]
        if self.temp_max_c is not None and self.temp_min_c is not None:
            parts.append(
                f"от {format_temp_c(self.temp_min_c, decimals=1)} "
                f"до {format_temp_c(self.temp_max_c, decimals=1)}"
            )
        if self.precipitation_mm is not None and self.precipitation_mm > 0.0:
            parts.append(f"осадки {self.precipitation_mm:.1f} мм")
        return ", ".join(parts)


def _calendar_doy_index(target_date: date) -> int:
    """Maps any calendar date onto a 0..364 index in a fixed non-leap reference year."""
    day_val = (
        _NON_LEAP_FEB_DAY
        if (target_date.month == _FEB_MONTH and target_date.day == _LEAP_DAY)
        else target_date.day
    )
    return (date(2001, target_date.month, day_val) - date(2001, 1, 1)).days


def _collect_window_temps(
    year_buckets: list[list[float]],
    target_date: date,
    *,
    window_days: int = _CLIMATE_WINDOW_DAYS,
) -> list[float]:
    """Pools daily mean temperatures across `+-window_days` around `target_date` with year wrap."""
    center = _calendar_doy_index(target_date)
    samples: list[float] = []
    for offset in range(-window_days, window_days + 1):
        slot = (center + offset) % _DAYS_PER_NON_LEAP_YEAR
        samples.extend(year_buckets[slot])
    return samples


class ClimateAnomalyClient:
    """Async Open-Meteo Archive client computing 30-year climatological temperature normals."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        timeout_sec: float = _CLIMATE_DEFAULT_TIMEOUT_SEC,
        max_concurrency: int = _CLIMATE_MAX_CONCURRENCY,
    ) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._year_cache: dict[tuple[float, float], list[list[float]]] = {}

    async def get_temperature_anomaly(
        self,
        *,
        lat: float,
        lon: float,
        target_date: date,
        current_temp_c: float,
    ) -> ClimateAnomalySnapshot | None:
        """Returns 30-year normal comparison for `(lat, lon, target_date)` or `None` on failure."""
        coord_key = (round(lat, 2), round(lon, 2))
        year_buckets = self._year_cache.get(coord_key)
        if year_buckets is None:
            fetched = await self._fetch_year_buckets(lat=lat, lon=lon)
            if fetched is None:
                return None
            if len(self._year_cache) >= _CLIMATE_CACHE_MAX_ENTRIES:
                self._year_cache.clear()
            self._year_cache[coord_key] = fetched
            year_buckets = fetched

        matching = _collect_window_temps(year_buckets, target_date)
        if len(matching) < _CLIMATE_MIN_SAMPLES:
            logger.warning(
                "Open-Meteo climate archive returned insufficient samples ({} < {})",
                len(matching),
                _CLIMATE_MIN_SAMPLES,
            )
            return None

        normal_mean = statistics.fmean(matching)
        delta_c = round(current_temp_c - normal_mean, 1)
        return ClimateAnomalySnapshot(
            normal_temp_c=round(normal_mean, 1),
            current_temp_c=current_temp_c,
            delta_c=delta_c,
            sample_days=len(matching),
            period_label=f"{_CLIMATE_START_YEAR}–{_CLIMATE_END_YEAR}",
        )

    async def _fetch_year_buckets(
        self,
        *,
        lat: float,
        lon: float,
    ) -> list[list[float]] | None:
        """Fetches 1991-2020 daily means from Open-Meteo Archive and buckets all 365 calendar days."""
        params: dict[str, str | float] = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": f"{_CLIMATE_START_YEAR}-01-01",
            "end_date": f"{_CLIMATE_END_YEAR}-12-31",
            "daily": "temperature_2m_mean",
            "timezone": "UTC",
        }
        response: httpx.Response | None = None
        async with self._semaphore:
            for attempt in range(1, _CLIMATE_MAX_ATTEMPTS + 1):
                try:
                    response = await self._http.get(
                        _OPEN_METEO_ARCHIVE_URL,
                        params=params,
                        timeout=self._timeout_sec,
                    )
                    break
                except (httpx.TimeoutException, httpx.ConnectError) as exc:
                    if attempt < _CLIMATE_MAX_ATTEMPTS:
                        logger.warning(
                            "Open-Meteo climate archive timeout/connect error (attempt {}/{}): {}",
                            attempt,
                            _CLIMATE_MAX_ATTEMPTS,
                            type(exc).__name__,
                        )
                        await asyncio.sleep(_CLIMATE_RETRY_BACKOFF_SEC)
                        continue
                    logger.warning(
                        "Open-Meteo climate archive fetch failed: {}: {}",
                        type(exc).__name__,
                        exc,
                    )
                    return None
                except httpx.HTTPError as exc:
                    logger.warning(
                        "Open-Meteo climate archive fetch failed: {}: {}",
                        type(exc).__name__,
                        exc,
                    )
                    return None

        if response is None:
            return None
        if response.status_code != HTTPStatus.OK:
            logger.warning("Open-Meteo climate archive returned HTTP {}", response.status_code)
            return None

        return _index_year_buckets(response)

    async def fetch_day_weather(
        self,
        *,
        lat: float,
        lon: float,
        target_date: date,
        today: date,
    ) -> HistoricalDayWeather | None:
        """Fetches historical daily weather for a past `target_date` via Open-Meteo Archive."""
        if target_date >= today:
            return None
        iso_day = target_date.isoformat()
        params: dict[str, str | float] = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": iso_day,
            "end_date": iso_day,
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        }
        try:
            response = await self._http.get(
                _OPEN_METEO_ARCHIVE_URL,
                params=params,
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            logger.warning("Open-Meteo historical day fetch failed for {}: {}: {}", iso_day, type(exc).__name__, exc)
            return None

        if response.status_code != HTTPStatus.OK:
            logger.warning(
                "Open-Meteo historical day returned HTTP {} for {}",
                response.status_code,
                iso_day,
            )
            return None

        return _extract_historical_day(response, target_date)


def _first_daily_float(daily: dict[str, _JsonValue], key: str) -> float | None:
    raw_list = daily.get(key)
    if not isinstance(raw_list, list) or not raw_list:
        return None
    val = raw_list[0]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _extract_historical_day(
    response: httpx.Response,
    target_date: date,
) -> HistoricalDayWeather | None:
    try:
        payload: _JsonValue = response.json()
    except ValueError as exc:
        logger.warning("Open-Meteo historical day JSON parse failed: {}", exc)
        return None
    if not isinstance(payload, dict):
        return None
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return None
    mean_c = _first_daily_float(daily, "temperature_2m_mean")
    if mean_c is None:
        return None
    return HistoricalDayWeather(
        target_date=target_date,
        temp_mean_c=round(mean_c, 1),
        temp_max_c=_first_daily_float(daily, "temperature_2m_max"),
        temp_min_c=_first_daily_float(daily, "temperature_2m_min"),
        precipitation_mm=_first_daily_float(daily, "precipitation_sum"),
    )


def compute_calendar_window_dates(
    target_date: date,
    *,
    window_days: int = _CLIMATE_WINDOW_DAYS,
) -> tuple[date, date]:
    """Helper returning `(start, end)` around `target_date` for diagnostics and tests."""
    return target_date - timedelta(days=window_days), target_date + timedelta(days=window_days)


def _index_year_buckets(response: httpx.Response) -> list[list[float]] | None:
    """Parses Open-Meteo Archive JSON into 365 calendar-day temperature buckets."""
    try:
        payload = response.json()
    except ValueError as exc:
        logger.warning("Open-Meteo climate archive JSON parse failed: {}", exc)
        return None
    if not isinstance(payload, dict):
        return None
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return None
    dates_raw = daily.get("time")
    temps_raw = daily.get("temperature_2m_mean")
    if not isinstance(dates_raw, list) or not isinstance(temps_raw, list):
        return None
    buckets: list[list[float]] = [[] for _ in range(_DAYS_PER_NON_LEAP_YEAR)]
    for iso_day, temp_val in zip(dates_raw, temps_raw, strict=False):
        if not isinstance(iso_day, str) or not isinstance(temp_val, (int, float)):
            continue
        try:
            parsed = date.fromisoformat(iso_day)
        except ValueError:
            continue
        buckets[_calendar_doy_index(parsed)].append(float(temp_val))
    return buckets
