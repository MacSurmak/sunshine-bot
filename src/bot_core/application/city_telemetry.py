"""Unified equal-telemetry collector for all geographic targets published on `ArtifactBus`.

Responsibility:
    Consumes `GeoTarget` records published by upstream DAG modifiers and
    concurrently fetches identical meteorological and geophysical telemetry for
    every target:
    - Today mode (`forecast_tomorrow=False`): live current weather + AQI +
      today's daylight delta + 30-year climatological normal (Open-Meteo ERA5).
    - Tomorrow mode (`forecast_tomorrow=True`): tomorrow's forecast
      (`/data/2.5/forecast`) + AQI + tomorrow's daylight delta + 30-year normal.
    - Planetary NOAA Kp-index fetched once per run.
    Formats prompt sections strictly by `GeoTarget.role` and each target's own
    `placement_hint` with zero hardcoded modifier names.

Invariants:
    - Zero modifier-specific name checks; deduplication and placement hints are
      driven strictly by `GeoTarget` attributes.
    - Never substitutes another city when the `current` location fails weather fetch.
    - Zero `+0°C` / `-0°C` formatting artifacts (delegated to `domain.formatting`).

Dependencies:
    asyncio, collections.abc, dataclasses, datetime, typing, loguru,
    bot_core.application.pipeline.artifacts, bot_core.domain.formatting,
    bot_core.infrastructure.clients.*.

Extension Point:
    Add new per-city meteorological/geophysical signals inside `_fetch_single_city`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from loguru import logger

from bot_core.application.pipeline.artifacts import GeoTarget, WeatherReport
from bot_core.domain.formatting import (
    format_climate_comparison,
    format_signed_int,
    format_temp_c,
    haversine_meters,
)
from bot_core.infrastructure.clients.geo import (
    GeoTelemetryClient,
    compute_daylight_delta_minutes,
    describe_kp_index,
)
from bot_core.infrastructure.clients.modifiers import (
    ClimateAnomalyClient,
    ClimateAnomalySnapshot,
)
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    TomorrowForecast,
    WeatherClientError,
    WeatherSnapshot,
)

_COORD_DEDUP_METERS: Final[float] = 15_000.0


@dataclass(frozen=True)
class UnifiedCityTelemetry:
    """Complete equal telemetry bundle for one geographic target."""

    target: GeoTarget
    weather_line: str
    report: WeatherReport
    lat: float | None
    lon: float | None
    aqi_label: str | None
    daylight_delta_min: int | None
    climate_anomaly: ClimateAnomalySnapshot | None

    def to_prompt_line(self) -> str:
        """Formats all available telemetry for this target into a single clean Russian line."""
        parts: list[str] = [self.weather_line]
        if self.target.extra_meta:
            parts.append(self.target.extra_meta)
        if self.aqi_label is not None:
            parts.append(f"воздух: {self.aqi_label}")
        if self.daylight_delta_min is not None and self.daylight_delta_min != 0:
            delta_str = format_signed_int(self.daylight_delta_min)
            parts.append(f"световой день: {delta_str} мин к предыдущему дню")
        if self.climate_anomaly is not None:
            cmp_text = format_climate_comparison(self.climate_anomaly.delta_c)
            parts.append(
                f"норма {self.climate_anomaly.period_label}: "
                f"{format_temp_c(self.climate_anomaly.normal_temp_c, decimals=1)} ({cmp_text})"
            )
        return "; ".join(parts)


@dataclass(frozen=True)
class UnifiedWeatherContext:
    """Bundled equal telemetry for all fetched geographic targets plus planetary Kp-index."""

    current_city: UnifiedCityTelemetry | None
    other_cities: tuple[UnifiedCityTelemetry, ...]
    kp_index: float | None
    forecast_tomorrow: bool
    target_date: date

    @property
    def all_cities(self) -> tuple[UnifiedCityTelemetry, ...]:
        """Returns all cities with successfully fetched weather in display order."""
        if self.current_city is None:
            return self.other_cities
        return (self.current_city, *self.other_cities)

    def format_prompt_lines(self) -> list[str]:
        """Formats weather telemetry grouped strictly by role (`current`, `saved`, other)."""
        horizon_label = (
            "Прогноз погоды на завтра"
            if self.forecast_tomorrow
            else "Текущая погода на сегодня"
        )
        lines: list[str] = []
        if self.current_city is not None:
            lines.append(
                f"Текущее местонахождение адресата (она физически здесь — "
                f"совет по одежде и выходу из дома давать ТОЛЬКО для этого места) — {horizon_label}:"
            )
            lines.append(f"- {self.current_city.to_prompt_line()}")
        elif any(city.target.role == "saved" for city in self.other_cities):
            lines.append(f"Текущее местонахождение ({horizon_label}): данные временно недоступны.")

        saved_cities = [city for city in self.other_cities if city.target.role == "saved"]
        modifier_cities = [city for city in self.other_cities if city.target.role != "saved"]

        if saved_cities:
            if lines:
                lines.append("")
            lines.append(
                f"Отслеживаемые города (родные и близкие места, адресата сейчас там НЕТ — "
                f"только погодный контраст, БЕЗ советов по одежде) — {horizon_label}:"
            )
            lines.extend(f"- {city.to_prompt_line()}" for city in saved_cities)

        if modifier_cities:
            if lines:
                lines.append("")
            lines.append(
                f"Погода в местах из модификаторов (раскрывай строго внутри абзаца "
                f"соответствующего модификатора, не смешивая с вводным блоком погоды) — {horizon_label}:"
            )
            for city in modifier_cities:
                prefix = f"{city.target.placement_hint} " if city.target.placement_hint else ""
                lines.append(f"- {prefix}{city.to_prompt_line()}")

        if self.kp_index is not None:
            if lines:
                lines.append("")
            lines.append(f"Геомагнитная обстановка: {describe_kp_index(self.kp_index)}")
        return lines

    def describe_for_trace(self) -> tuple[int, int, str]:
        """Returns `(climate_ok, total_cities, detail_summary)` for the admin trace."""
        cities = self.all_cities
        climate_ok = sum(1 for c in cities if c.climate_anomaly is not None)
        parts: list[str] = []
        for c in cities:
            if c.climate_anomaly is not None:
                parts.append(
                    f"{c.target.label} ({format_temp_c(c.climate_anomaly.delta_c, decimals=1)})"
                )
            else:
                parts.append(f"{c.target.label} (норма ✗)")
        return climate_ok, len(cities), ", ".join(parts)


def _is_near_existing(target: GeoTarget, existing: Sequence[GeoTarget]) -> bool:
    if target.lat is None or target.lon is None:
        return False
    return any(
        item.lat is not None
        and item.lon is not None
        and haversine_meters(item.lat, item.lon, target.lat, target.lon) < _COORD_DEDUP_METERS
        for item in existing
    )


def deduplicate_geo_targets(targets: Sequence[GeoTarget]) -> list[GeoTarget]:
    """Deduplicates `GeoTarget` entries honoring `dedup_near_existing` within 15 km."""
    ordered = sorted(targets, key=lambda item: 0 if item.role == "current" else (1 if item.role == "saved" else 2))
    deduped: list[GeoTarget] = []
    for target in ordered:
        if target.dedup_near_existing and _is_near_existing(target, deduped):
            continue
        deduped.append(target)
    return deduped


async def _fetch_weather_or_forecast(
    *,
    weather_client: OpenWeatherClient,
    target: GeoTarget,
    forecast_tomorrow: bool,
    weather_date: date,
) -> WeatherSnapshot | TomorrowForecast:
    if forecast_tomorrow:
        if target.lat is not None and target.lon is not None:
            return await weather_client.get_tomorrow_forecast_by_coords(
                lat=target.lat,
                lon=target.lon,
                target_date=weather_date,
                label=target.label,
            )
        query = target.query_city if target.query_city else target.label
        return await weather_client.get_tomorrow_forecast_by_city(
            query,
            target_date=weather_date,
            label=target.label,
        )
    if target.lat is not None and target.lon is not None:
        return await weather_client.get_by_coords(
            lat=target.lat,
            lon=target.lon,
            label=target.label,
        )
    query = target.query_city if target.query_city else target.label
    return await weather_client.get_by_city(query, label=target.label)


def _build_weather_report(
    target: GeoTarget,
    wx: WeatherSnapshot | TomorrowForecast,
    climate_anomaly: ClimateAnomalySnapshot | None,
) -> WeatherReport:
    mean_c = climate_anomaly.normal_temp_c if climate_anomaly is not None else None
    delta_c = climate_anomaly.delta_c if climate_anomaly is not None else None
    if isinstance(wx, TomorrowForecast):
        return WeatherReport(
            label=target.label,
            role=target.role,
            temp_c=None,
            temp_min_c=wx.temp_min_c,
            temp_max_c=wx.temp_max_c,
            feels_like_c=wx.feels_like_min_c,
            description=wx.description,
            climate_mean_c=mean_c,
            anomaly_c=delta_c,
            is_forecast=True,
        )
    return WeatherReport(
        label=target.label,
        role=target.role,
        temp_c=wx.temp_c,
        temp_min_c=None,
        temp_max_c=None,
        feels_like_c=wx.feels_like_c,
        description=wx.description,
        climate_mean_c=mean_c,
        anomaly_c=delta_c,
        is_forecast=False,
    )


async def _fetch_single_city(
    *,
    target: GeoTarget,
    forecast_tomorrow: bool,
    weather_date: date,
    weather_client: OpenWeatherClient,
    climate_client: ClimateAnomalyClient | None,
) -> UnifiedCityTelemetry | None:
    try:
        wx = await _fetch_weather_or_forecast(
            weather_client=weather_client,
            target=target,
            forecast_tomorrow=forecast_tomorrow,
            weather_date=weather_date,
        )
    except WeatherClientError as exc:
        logger.warning("Unified telemetry weather skipped for '{}': {}", target.label, exc)
        return None

    lat = wx.lat if wx.lat is not None else target.lat
    lon = wx.lon if wx.lon is not None else target.lon
    ref_temp_c = float(wx.temp_mean_c) if isinstance(wx, TomorrowForecast) else float(wx.temp_c)

    aqi_task = (
        weather_client.get_air_quality(lat=lat, lon=lon)
        if lat is not None and lon is not None
        else asyncio.sleep(0, result=None)
    )
    climate_task = (
        climate_client.get_temperature_anomaly(
            lat=lat,
            lon=lon,
            target_date=weather_date,
            current_temp_c=ref_temp_c,
        )
        if climate_client is not None and lat is not None and lon is not None
        else asyncio.sleep(0, result=None)
    )
    aqi_res, climate_res = await asyncio.gather(aqi_task, climate_task, return_exceptions=True)

    if isinstance(aqi_res, BaseException):
        logger.warning("Unexpected AQI telemetry error for '{}': {}", target.label, aqi_res)
    if isinstance(climate_res, BaseException):
        logger.warning("Unexpected climate telemetry error for '{}': {}", target.label, climate_res)

    aqi_label = aqi_res if isinstance(aqi_res, str) else None
    climate_anomaly = climate_res if isinstance(climate_res, ClimateAnomalySnapshot) else None
    daylight_delta_min = (
        compute_daylight_delta_minutes(lat, weather_date) if lat is not None else None
    )

    return UnifiedCityTelemetry(
        target=target,
        weather_line=wx.to_prompt_line(),
        report=_build_weather_report(target, wx, climate_anomaly),
        lat=lat,
        lon=lon,
        aqi_label=aqi_label,
        daylight_delta_min=daylight_delta_min,
        climate_anomaly=climate_anomaly,
    )


async def collect_unified_weather_context(
    *,
    targets: Sequence[GeoTarget],
    forecast_tomorrow: bool,
    local_today: date,
    weather_client: OpenWeatherClient,
    geo_client: GeoTelemetryClient | None,
    climate_client: ClimateAnomalyClient | None,
) -> UnifiedWeatherContext:
    """Concurrently collects identical full telemetry for every deduplicated target plus Kp-index."""
    deduped = deduplicate_geo_targets(targets)
    weather_date = local_today + timedelta(days=1) if forecast_tomorrow else local_today
    city_tasks = [
        _fetch_single_city(
            target=target,
            forecast_tomorrow=forecast_tomorrow,
            weather_date=weather_date,
            weather_client=weather_client,
            climate_client=climate_client,
        )
        for target in deduped
    ]
    kp_task = (
        geo_client.get_latest_kp_index()
        if geo_client is not None and not forecast_tomorrow
        else asyncio.sleep(0, result=None)
    )
    raw_results = await asyncio.gather(*city_tasks, kp_task, return_exceptions=True)

    city_raw = raw_results[:-1]
    kp_raw = raw_results[-1]
    if isinstance(kp_raw, BaseException):
        logger.warning("Unexpected Kp-index telemetry error: {}", kp_raw)
    kp_index = kp_raw if isinstance(kp_raw, float) else None

    current_city: UnifiedCityTelemetry | None = None
    other_cities: list[UnifiedCityTelemetry] = []
    for target, item in zip(deduped, city_raw, strict=True):
        if isinstance(item, UnifiedCityTelemetry):
            if target.role == "current" and current_city is None:
                current_city = item
            else:
                other_cities.append(item)
        elif isinstance(item, BaseException):
            logger.warning("Unexpected unified telemetry error for '{}': {}", target.label, item)

    return UnifiedWeatherContext(
        current_city=current_city,
        other_cities=tuple(other_cities),
        kp_index=kp_index,
        forecast_tomorrow=forecast_tomorrow,
        target_date=weather_date,
    )
