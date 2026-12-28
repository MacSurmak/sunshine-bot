"""Async OpenWeatherMap client preserving botRW_weather.py wind guidance + air quality.

Responsibility:
    Fetches live weather by exact coordinates or by city name using the shared
    managed `httpx.AsyncClient`, plus optional free Air Pollution AQI lookups.

Invariants:
    - Zero synchronous HTTP calls; strictly uses the injected `httpx.AsyncClient`.
    - API key comes strictly from `SecretStr` (never hardcoded or logged).
    - Preserves the 4 wind-speed advice tiers from the original `botRW_weather.py`.
    - Prompt summaries (`to_prompt_line()`) are strictly in Russian so no English
      labels leak into generated digests.

Dependencies:
    datetime, http, types, typing, httpx, loguru, pydantic, bot_core.domain.exceptions.

Extension Point:
    Add future OpenWeatherMap endpoints or forecast metrics
    as sibling methods or a separate client.
"""

from __future__ import annotations

import asyncio
import statistics
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from http import HTTPStatus
from types import MappingProxyType
from typing import Final

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, SecretStr

from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue, format_temp_c

_OWM_CURRENT_URL: Final[str] = "https://api.openweathermap.org/data/2.5/weather"
_OWM_FORECAST_URL: Final[str] = "https://api.openweathermap.org/data/2.5/forecast"
_DAYTIME_START_HOUR: Final[int] = 9
_DAYTIME_END_HOUR: Final[int] = 18
_OWM_AIR_POLLUTION_URL: Final[str] = "https://api.openweathermap.org/data/2.5/air_pollution"
_OWM_GEO_DIRECT_URL: Final[str] = "https://api.openweathermap.org/geo/1.0/direct"
_GEO_DEDUP_DEG: Final[float] = 0.25
_MAX_DISAMBIGUATION_OPTIONS: Final[int] = 5
_WIND_CALM_MAX: Final[int] = 5
_WIND_BREEZY_MAX: Final[int] = 10
_WIND_STRONG_MAX: Final[int] = 20
_SECONDS_PER_HOUR: Final[int] = 3600
_SECONDS_PER_MINUTE: Final[int] = 60
_MAX_HTTP_ATTEMPTS: Final[int] = 3
_RETRY_BASE_DELAY_SEC: Final[float] = 0.5

_AQI_LABELS_RU: Final[MappingProxyType[int, str]] = MappingProxyType(
    {
        1: "отличный (AQI 1/5)",
        2: "хороший (AQI 2/5)",
        3: "умеренный (AQI 3/5)",
        4: "плохой (AQI 4/5)",
        5: "очень плохой (AQI 5/5)",
    }
)



@dataclass(frozen=True, slots=True)
class GeoCandidate:
    """Deduplicated geocoding candidate returned by OpenWeatherMap Direct Geocoding API."""

    name: str
    state: str
    country: str
    lat: float
    lon: float

    def display_label(self) -> str:
        """Formats a concise human-readable button label with region and country code."""
        if self.state and self.state.casefold() != self.name.casefold():
            return f"{self.name} — {self.state} ({self.country})"
        if self.country:
            return f"{self.name} ({self.country})"
        return self.name


def resolve_city_candidates(
    query: str,
    candidates: list[GeoCandidate],
    *,
    preferred_country: str = "RU",
) -> tuple[GeoCandidate | None, list[GeoCandidate]]:
    """Decides whether a geocoding result is unambiguous or needs user disambiguation."""
    if not candidates:
        return None, []
    if len(candidates) == 1 or "," in query:
        return candidates[0], []
    if preferred_country:
        in_preferred = [c for c in candidates if c.country == preferred_country]
        if len(in_preferred) == 1:
            return in_preferred[0], []
        if len(in_preferred) > 1:
            return None, in_preferred[:_MAX_DISAMBIGUATION_OPTIONS]
    return None, candidates[:_MAX_DISAMBIGUATION_OPTIONS]


def _parse_geo_candidates(raw_items: list[dict[str, JsonValue]], *, lang: str) -> list[GeoCandidate]:
    results: list[GeoCandidate] = []
    for item in raw_items:
        raw_lat = item.get("lat")
        raw_lon = item.get("lon")
        raw_name = item.get("name")
        if not isinstance(raw_lat, (int, float)) or not isinstance(raw_lon, (int, float)):
            continue
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        local_names = item.get("local_names")
        localized = (
            local_names.get(lang)
            if isinstance(local_names, dict) and isinstance(local_names.get(lang), str)
            else None
        )
        name = localized.strip() if isinstance(localized, str) and localized.strip() else raw_name.strip()
        raw_state = item.get("state")
        state = raw_state.strip() if isinstance(raw_state, str) else ""
        raw_country = item.get("country")
        country = raw_country.strip().upper() if isinstance(raw_country, str) else ""
        lat = float(raw_lat)
        lon = float(raw_lon)
        is_dup = any(
            existing.country == country
            and abs(existing.lat - lat) < _GEO_DEDUP_DEG
            and abs(existing.lon - lon) < _GEO_DEDUP_DEG
            for existing in results
        )
        if not is_dup:
            results.append(GeoCandidate(name=name, state=state, country=country, lat=lat, lon=lon))
    return results


class WeatherClientError(BotCoreError):
    """Raised when OpenWeatherMap returns an unexpected HTTP or payload error."""


class WeatherNotFoundError(WeatherClientError):
    """Raised when a requested city name cannot be resolved by OpenWeatherMap."""


class _OwmCoord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    lat: float | None = None
    lon: float | None = None


class _OwmMain(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    temp: float
    feels_like: float
    humidity: int
    pressure: int


class _OwmWind(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    speed: float = 0.0


class _OwmWeatherItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    description: str


class _OwmSys(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    sunrise: int = 0
    sunset: int = 0


class _OwmPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    coord: _OwmCoord = _OwmCoord()
    main: _OwmMain
    wind: _OwmWind
    weather: tuple[_OwmWeatherItem, ...]
    sys: _OwmSys


class WeatherSnapshot(BaseModel):
    """Normalized, immutable weather snapshot for display and Russian LLM prompt context."""

    model_config = ConfigDict(frozen=True)

    label: str
    city_name: str
    temp_c: int
    feels_like_c: int
    wind_speed_ms: int
    wind_advice_key: str
    description: str
    humidity_pct: int
    pressure_hpa: int
    sunrise_utc: datetime | None
    sunset_utc: datetime | None
    daylight_hm: str
    lat: float | None = None
    lon: float | None = None

    def to_prompt_line(self) -> str:
        """Formats a concise single-line Russian summary for LLM digest prompts."""
        daylight_part = f", световой день {self.daylight_hm}" if self.daylight_hm else ""
        return (
            f"{self.label}: {format_temp_c(self.temp_c)} "
            f"(ощущается как {format_temp_c(self.feels_like_c)}), "
            f"{self.description}, ветер {self.wind_speed_ms} м/с, "
            f"влажность {self.humidity_pct}%{daylight_part}"
        )


class _OwmForecastCity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    coord: _OwmCoord = _OwmCoord()
    timezone: int = 0
    sunrise: int = 0
    sunset: int = 0


class _OwmForecastItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    dt: int
    main: _OwmMain
    wind: _OwmWind
    weather: tuple[_OwmWeatherItem, ...]
    pop: float = 0.0


class _OwmForecastPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    city: _OwmForecastCity
    list: tuple[_OwmForecastItem, ...]


class TomorrowForecast(BaseModel):
    """Normalized next-day weather forecast aggregated from OpenWeather 3-hour slots."""

    model_config = ConfigDict(frozen=True)

    label: str
    city_name: str
    target_date: date
    temp_min_c: int
    temp_max_c: int
    temp_mean_c: float
    feels_like_min_c: int
    feels_like_max_c: int
    wind_max_ms: int
    humidity_avg_pct: int
    pop_pct: int
    description: str
    daylight_hm: str
    lat: float | None = None
    lon: float | None = None

    def to_prompt_line(self) -> str:
        """Formats a concise single-line Russian forecast summary for evening digests."""
        temp_range = (
            format_temp_c(self.temp_min_c)
            if self.temp_min_c == self.temp_max_c
            else f"от {format_temp_c(self.temp_min_c)} до {format_temp_c(self.temp_max_c)}"
        )
        feels_range = (
            format_temp_c(self.feels_like_min_c)
            if self.feels_like_min_c == self.feels_like_max_c
            else f"от {format_temp_c(self.feels_like_min_c)} до {format_temp_c(self.feels_like_max_c)}"
        )
        pop_part = f", вероятность осадков {self.pop_pct}%" if self.pop_pct > 0 else ""
        daylight_part = f", световой день {self.daylight_hm}" if self.daylight_hm else ""
        return (
            f"{self.label} (прогноз на завтра): {temp_range} "
            f"(ощущается {feels_range}), {self.description}{pop_part}, "
            f"ветер до {self.wind_max_ms} м/с, влажность {self.humidity_avg_pct}%{daylight_part}"
        )


def _aggregate_forecast_day(
    *,
    payload: _OwmForecastPayload,
    target_date: date,
    label_override: str | None,
    fallback_coords: tuple[float, float] | None,
) -> TomorrowForecast:
    """Aggregates 3-hour OpenWeather forecast entries for `target_date` in city local time."""
    offset = timedelta(seconds=payload.city.timezone)
    day_items: list[tuple[datetime, _OwmForecastItem]] = []
    for item in payload.list:
        local_dt = datetime.fromtimestamp(item.dt, tz=UTC) + offset
        if local_dt.date() == target_date:
            day_items.append((local_dt, item))
    if not day_items:
        msg = f"OpenWeatherMap forecast contains no slots for {target_date.isoformat()}"
        raise WeatherClientError(msg)

    temps = [entry.main.temp for _, entry in day_items]
    feels = [entry.main.feels_like for _, entry in day_items]
    winds = [entry.wind.speed for _, entry in day_items]
    humidities = [entry.main.humidity for _, entry in day_items]
    pops = [entry.pop for _, entry in day_items]

    daytime_descs = [
        entry.weather[0].description
        for local_dt, entry in day_items
        if entry.weather and _DAYTIME_START_HOUR <= local_dt.hour <= _DAYTIME_END_HOUR
    ]
    all_descs = [entry.weather[0].description for _, entry in day_items if entry.weather]
    chosen_descs = daytime_descs if daytime_descs else all_descs
    description = Counter(chosen_descs).most_common(1)[0][0] if chosen_descs else ""

    _, _, daylight_hm = _format_daylight(payload.city.sunrise, payload.city.sunset)
    lat = (
        payload.city.coord.lat
        if payload.city.coord.lat is not None
        else (fallback_coords[0] if fallback_coords else None)
    )
    lon = (
        payload.city.coord.lon
        if payload.city.coord.lon is not None
        else (fallback_coords[1] if fallback_coords else None)
    )
    return TomorrowForecast(
        label=label_override if label_override else payload.city.name,
        city_name=payload.city.name,
        target_date=target_date,
        temp_min_c=round(min(temps)),
        temp_max_c=round(max(temps)),
        temp_mean_c=round(statistics.fmean(temps), 1),
        feels_like_min_c=round(min(feels)),
        feels_like_max_c=round(max(feels)),
        wind_max_ms=round(max(winds)),
        humidity_avg_pct=round(statistics.fmean(humidities)),
        pop_pct=round(max(pops) * 100),
        description=description,
        daylight_hm=daylight_hm,
        lat=lat,
        lon=lon,
    )


def classify_wind_advice_key(wind_speed_ms: int) -> str:
    """Maps rounded wind speed (m/s) to the 4 original botRW_weather.py tiers."""
    if wind_speed_ms < _WIND_CALM_MAX:
        return "calm"
    if wind_speed_ms < _WIND_BREEZY_MAX:
        return "breezy"
    if wind_speed_ms < _WIND_STRONG_MAX:
        return "strong"
    return "storm"


def _format_daylight(sunrise_ts: int, sunset_ts: int) -> tuple[datetime | None, datetime | None, str]:
    if sunrise_ts <= 0 or sunset_ts <= sunrise_ts:
        return None, None, ""
    sunrise = datetime.fromtimestamp(sunrise_ts, tz=UTC)
    sunset = datetime.fromtimestamp(sunset_ts, tz=UTC)
    total_sec = sunset_ts - sunrise_ts
    hours = total_sec // _SECONDS_PER_HOUR
    minutes = (total_sec % _SECONDS_PER_HOUR) // _SECONDS_PER_MINUTE
    return sunrise, sunset, f"{hours} ч {minutes:02d} мин"


class OpenWeatherClient:
    """Async OpenWeatherMap Current Weather + Air Pollution client backed by httpx."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        api_key: SecretStr,
        *,
        timeout_sec: float = 15.0,
    ) -> None:
        self._http = http_client
        self._api_key = api_key
        self._timeout_sec = timeout_sec

    async def get_by_coords(
        self,
        *,
        lat: float,
        lon: float,
        label: str,
        lang: str = "ru",
    ) -> WeatherSnapshot:
        """Fetches hyperlocal weather for exact WGS84 coordinates."""
        params: dict[str, str | float] = {
            "lat": lat,
            "lon": lon,
            "units": "metric",
            "lang": lang,
            "appid": self._api_key.get_secret_value(),
        }
        return await self._fetch(params=params, label_override=label, fallback_coords=(lat, lon))

    async def get_by_city(
        self,
        city_query: str,
        *,
        label: str | None = None,
        lang: str = "ru",
    ) -> WeatherSnapshot:
        """Fetches current weather for a named city (e.g. 'Kirov,RU' or user text)."""
        cleaned = city_query.strip()
        if not cleaned:
            msg = "City query must not be empty"
            raise WeatherNotFoundError(msg)
        params: dict[str, str | float] = {
            "q": cleaned,
            "units": "metric",
            "lang": lang,
            "appid": self._api_key.get_secret_value(),
        }
        return await self._fetch(params=params, label_override=label, fallback_coords=None)

    async def get_tomorrow_forecast_by_coords(
        self,
        *,
        lat: float,
        lon: float,
        target_date: date,
        label: str,
        lang: str = "ru",
    ) -> TomorrowForecast:
        """Fetches aggregated next-day forecast for exact WGS84 coordinates."""
        params: dict[str, str | float] = {
            "lat": lat,
            "lon": lon,
            "units": "metric",
            "lang": lang,
            "appid": self._api_key.get_secret_value(),
        }
        return await self._fetch_forecast(
            params=params,
            target_date=target_date,
            label_override=label,
            fallback_coords=(lat, lon),
        )

    async def get_tomorrow_forecast_by_city(
        self,
        city_query: str,
        *,
        target_date: date,
        label: str | None = None,
        lang: str = "ru",
    ) -> TomorrowForecast:
        """Fetches aggregated next-day forecast for a named city."""
        cleaned = city_query.strip()
        if not cleaned:
            msg = "City query must not be empty"
            raise WeatherNotFoundError(msg)
        params: dict[str, str | float] = {
            "q": cleaned,
            "units": "metric",
            "lang": lang,
            "appid": self._api_key.get_secret_value(),
        }
        return await self._fetch_forecast(
            params=params,
            target_date=target_date,
            label_override=label,
            fallback_coords=None,
        )

    async def geocode_city(
        self,
        city_query: str,
        *,
        lang: str = "ru",
        limit: int = 5,
    ) -> list[GeoCandidate]:
        """Resolves a city query into deduplicated geographic candidates (fail-safe empty list)."""
        cleaned = city_query.strip()
        if not cleaned:
            return []
        params: dict[str, str | int] = {
            "q": cleaned,
            "limit": limit,
            "appid": self._api_key.get_secret_value(),
        }
        try:
            response = await self._get_with_retry(_OWM_GEO_DIRECT_URL, params=params)
        except httpx.HTTPError as exc:
            logger.warning(
                "OpenWeatherMap direct geocoding failed for '{}': {}: {}",
                cleaned,
                type(exc).__name__,
                exc,
            )
            return []

        if response.status_code != HTTPStatus.OK:
            logger.warning(
                "OpenWeatherMap direct geocoding returned HTTP {} for '{}'",
                response.status_code,
                cleaned,
            )
            return []
        try:
            data: JsonValue = response.json()
        except ValueError as exc:
            logger.warning("OpenWeatherMap direct geocoding JSON parse failed: {}", exc)
            return []
        if not isinstance(data, list):
            return []
        dict_items = [item for item in data if isinstance(item, dict)]
        return _parse_geo_candidates(dict_items, lang=lang)

    async def get_air_quality(self, *, lat: float, lon: float) -> str | None:
        """Fetches free OpenWeatherMap Air Pollution AQI label in Russian (fail-safe None)."""
        params: dict[str, str | float] = {
            "lat": lat,
            "lon": lon,
            "appid": self._api_key.get_secret_value(),
        }
        try:
            response = await self._get_with_retry(_OWM_AIR_POLLUTION_URL, params=params)
        except httpx.HTTPError as exc:
            logger.warning(
                "OpenWeatherMap AQI fetch failed: {}: {}",
                type(exc).__name__,
                exc,
            )
            return None

        if response.status_code != HTTPStatus.OK:
            logger.warning("OpenWeatherMap AQI returned HTTP {}", response.status_code)
            return None

        try:
            data: JsonValue = response.json()
        except ValueError as exc:
            logger.warning("OpenWeatherMap AQI JSON parse failed: {}", exc)
            return None

        aqi_label: str | None = None
        if isinstance(data, dict):
            items = data.get("list")
            if isinstance(items, list) and items and isinstance(items[0], dict):
                main_block = items[0].get("main")
                if isinstance(main_block, dict):
                    raw_aqi = main_block.get("aqi")
                    if isinstance(raw_aqi, int) and not isinstance(raw_aqi, bool):
                        aqi_label = _AQI_LABELS_RU.get(raw_aqi)
        return aqi_label

    async def _get_with_retry(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | float],
    ) -> httpx.Response:
        """Executes an OpenWeatherMap GET request with retry on transient timeouts/connect errors."""
        for attempt in range(1, _MAX_HTTP_ATTEMPTS + 1):
            try:
                return await self._http.get(
                    url,
                    params=params,
                    timeout=self._timeout_sec,
                )
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                if attempt >= _MAX_HTTP_ATTEMPTS:
                    raise
                logger.warning(
                    "OpenWeatherMap transient {} (attempt {}/{}), retrying: {}",
                    type(exc).__name__,
                    attempt,
                    _MAX_HTTP_ATTEMPTS,
                    exc,
                )
                await asyncio.sleep(_RETRY_BASE_DELAY_SEC * attempt)
        msg = "Unreachable retry loop exit in OpenWeatherClient._get_with_retry"
        raise WeatherClientError(msg)

    async def _fetch(
        self,
        *,
        params: dict[str, str | float],
        label_override: str | None,
        fallback_coords: tuple[float, float] | None,
    ) -> WeatherSnapshot:
        try:
            response = await self._get_with_retry(_OWM_CURRENT_URL, params=params)
        except httpx.HTTPError as exc:
            msg = f"OpenWeatherMap request failed ({type(exc).__name__}): {exc}"
            raise WeatherClientError(msg) from exc

        if response.status_code == HTTPStatus.NOT_FOUND:
            msg = f"City not found in OpenWeatherMap: {params.get('q', '')}"
            raise WeatherNotFoundError(msg)
        if response.status_code != HTTPStatus.OK:
            msg = f"OpenWeatherMap returned HTTP {response.status_code}"
            raise WeatherClientError(msg)

        parsed = _OwmPayload.model_validate(response.json())
        wind_ms = round(parsed.wind.speed)
        description = parsed.weather[0].description if parsed.weather else ""
        sunrise, sunset, daylight_hm = _format_daylight(parsed.sys.sunrise, parsed.sys.sunset)
        lat = parsed.coord.lat if parsed.coord.lat is not None else (fallback_coords[0] if fallback_coords else None)
        lon = parsed.coord.lon if parsed.coord.lon is not None else (fallback_coords[1] if fallback_coords else None)
        return WeatherSnapshot(
            label=label_override if label_override else parsed.name,
            city_name=parsed.name,
            temp_c=round(parsed.main.temp),
            feels_like_c=round(parsed.main.feels_like),
            wind_speed_ms=wind_ms,
            wind_advice_key=classify_wind_advice_key(wind_ms),
            description=description,
            humidity_pct=parsed.main.humidity,
            pressure_hpa=parsed.main.pressure,
            sunrise_utc=sunrise,
            sunset_utc=sunset,
            daylight_hm=daylight_hm,
            lat=lat,
            lon=lon,
        )

    async def _fetch_forecast(
        self,
        *,
        params: dict[str, str | float],
        target_date: date,
        label_override: str | None,
        fallback_coords: tuple[float, float] | None,
    ) -> TomorrowForecast:
        try:
            response = await self._get_with_retry(_OWM_FORECAST_URL, params=params)
        except httpx.HTTPError as exc:
            msg = f"OpenWeatherMap forecast request failed ({type(exc).__name__}): {exc}"
            raise WeatherClientError(msg) from exc

        if response.status_code == HTTPStatus.NOT_FOUND:
            msg = f"City not found in OpenWeatherMap forecast: {params.get('q', '')}"
            raise WeatherNotFoundError(msg)
        if response.status_code != HTTPStatus.OK:
            msg = f"OpenWeatherMap forecast returned HTTP {response.status_code}"
            raise WeatherClientError(msg)

        parsed = _OwmForecastPayload.model_validate(response.json())
        return _aggregate_forecast_day(
            payload=parsed,
            target_date=target_date,
            label_override=label_override,
            fallback_coords=fallback_coords,
        )
