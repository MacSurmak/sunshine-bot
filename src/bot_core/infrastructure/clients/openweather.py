"""Async OpenWeatherMap client preserving botRW_weather.py wind guidance + hyperlocal coords.

Responsibility:
    Fetches live weather by exact coordinates (e.g. MSU Main Building / ГЗ МГУ)
    or by city name (Kirov, Noyabrsk, or any user-entered city) using the shared
    managed `httpx.AsyncClient`.

Invariants:
    - Zero synchronous HTTP calls; strictly uses the injected `httpx.AsyncClient`.
    - API key comes strictly from `SecretStr` (never hardcoded or logged).
    - Preserves the 4 wind-speed advice tiers from the original `botRW_weather.py`.

Dependencies:
    datetime, typing, httpx, pydantic, bot_core.domain.exceptions.

Extension Point:
    Add Phase 2 forecast/historical weather methods (e.g. Open-Meteo historical
    API for Immich photo dates) as sibling methods or a separate client.
"""

from __future__ import annotations

from datetime import UTC, datetime
from http import HTTPStatus
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr

from bot_core.domain.exceptions import BotCoreError

_OWM_CURRENT_URL: Final[str] = "https://api.openweathermap.org/data/2.5/weather"
_WIND_CALM_MAX: Final[int] = 5
_WIND_BREEZY_MAX: Final[int] = 10
_WIND_STRONG_MAX: Final[int] = 20
_SECONDS_PER_HOUR: Final[int] = 3600
_SECONDS_PER_MINUTE: Final[int] = 60


class WeatherClientError(BotCoreError):
    """Raised when OpenWeatherMap returns an unexpected HTTP or payload error."""


class WeatherNotFoundError(WeatherClientError):
    """Raised when a requested city name cannot be resolved by OpenWeatherMap."""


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
    main: _OwmMain
    wind: _OwmWind
    weather: tuple[_OwmWeatherItem, ...]
    sys: _OwmSys


class WeatherSnapshot(BaseModel):
    """Normalized, immutable weather snapshot for display and LLM prompt context."""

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

    def to_prompt_line(self) -> str:
        """Formats a concise single-line summary for LLM morning digest prompts."""
        daylight_part = f", daylight {self.daylight_hm}" if self.daylight_hm else ""
        return (
            f"{self.label}: {self.temp_c:+d}°C (feels {self.feels_like_c:+d}°C), "
            f"{self.description}, wind {self.wind_speed_ms} m/s, "
            f"humidity {self.humidity_pct}%{daylight_part}"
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
    return sunrise, sunset, f"{hours}h {minutes:02d}m"


class OpenWeatherClient:
    """Async OpenWeatherMap Current Weather client backed by a shared httpx client."""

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
        return await self._fetch(params=params, label_override=label)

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
        return await self._fetch(params=params, label_override=label)

    async def _fetch(
        self,
        *,
        params: dict[str, str | float],
        label_override: str | None,
    ) -> WeatherSnapshot:
        try:
            response = await self._http.get(
                _OWM_CURRENT_URL,
                params=params,
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            msg = f"OpenWeatherMap request failed: {exc}"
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
        return WeatherSnapshot(
            label=label_override or parsed.name,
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
        )
