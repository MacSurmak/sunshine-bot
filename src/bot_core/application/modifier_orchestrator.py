"""Algorithmic digest modifier orchestrator (2-3 modifiers per digest with anti-repeat & backfill).

Responsibility:
    Randomly selects 2-3 thematic modifiers per digest with anti-repeat cooldown
    (including explicit `exclude_kinds` so evening digests never duplicate morning
    modifiers), prepares non-searchable local/media assets BEFORE invoking the LLM
    (GeoNames `world_city` target, Immich original photo + EXIF/Nominatim/day-route
    stay-point clustering/historical weather), emits unified `CityTarget` entries
    so `DigestService` fetches equal weather/AQI/daylight/climate telemetry for ALL
    mentioned cities, and emits strict web-search assignments for `world_city`,
    `earth_news`, and `this_day_in_history`.

Invariants:
    - Zero automated Wikipedia/RSS/OnThisDay scraping in Python; the LLM agent
      searches the web itself via `search_web` under strict source rules.
    - Weather and 30-year climatological normal telemetry are NOT fetched inside this
      orchestrator; `CityTarget` records are returned so `DigestService` fetches
      identical base telemetry for every city.
    - Backfill guarantee: if a selected upstream modifier fails, the orchestrator
      logs a WARNING and backfills from remaining available modifiers.
    - Zero module-level mutable state (`NO-GLOBAL-MUTABLE-STATE`).

Dependencies:
    asyncio, collections, dataclasses, datetime, enum, html, json, math, secrets,
    typing, loguru, bot_core.infrastructure.clients.*.

Extension Point:
    Register new `ModifierKind` branches here and handle them in `_run_modifier`.
"""

from __future__ import annotations

import asyncio
import html
import json
import math
import secrets
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import Final

from loguru import logger

from bot_core.infrastructure.clients.geo import (
    ClimateZone,
    WorldCityCatalog,
    classify_climate_zone,
)
from bot_core.infrastructure.clients.immich import ImmichAsset, ImmichClient, ImmichClientError
from bot_core.infrastructure.clients.modifiers import (
    ClimateAnomalyClient,
    HistoricalDayWeather,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient

_MIN_MODIFIERS_PER_DIGEST: Final[int] = 2
_MAX_MODIFIERS_PER_DIGEST: Final[int] = 3
_RECENT_ZONES_WINDOW: Final[int] = 2
_RECENT_COUNTRIES_WINDOW: Final[int] = 5
_RECENT_IMMICH_IDS_WINDOW: Final[int] = 30
_EARTH_RADIUS_M: Final[float] = 6_371_000.0
_STAY_POINT_RADIUS_M: Final[float] = 500.0
_MAX_ROUTE_STOPS: Final[int] = 4
_DEFAULT_GEOCODE_DELAY_SEC: Final[float] = 0.8

WEEKDAYS_RU: Final[tuple[str, ...]] = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)
MONTHS_GENITIVE_RU: Final[tuple[str, ...]] = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)


class ModifierKind(StrEnum):
    """Supported algorithmic digest modifiers."""

    WORLD_CITY = "world_city"
    EARTH_NEWS = "earth_news"
    THIS_DAY_IN_HISTORY = "this_day_in_history"
    IMMICH_MEMORY = "immich_memory"


@dataclass(frozen=True)
class CityTarget:
    """Unified city descriptor for equal weather, AQI, daylight, and climate telemetry."""

    label: str
    lat: float | None
    lon: float | None
    query_city: str | None
    role: str
    extra_meta: str = ""


@dataclass(frozen=True)
class DigestPhoto:
    """Pre-fetched Telegram-ready photo attachment from a shared Immich album."""

    asset_id: str
    image_bytes: bytes
    filename: str
    caption: str


@dataclass(frozen=True)
class ModifierPayload:
    """Single prepared modifier block ready for LLM context injection."""

    kind: ModifierKind
    heading: str
    fact_line: str
    summary_label: str = ""


@dataclass(frozen=True)
class _ModifierRunOutcome:
    """Internal result returned by a single modifier execution."""

    payload: ModifierPayload
    photo: DigestPhoto | None = None
    city_target: CityTarget | None = None


@dataclass(frozen=True, slots=True)
class _DayRouteStop:
    """Chronological GPS stay-point cluster aggregated from same-day album photos."""

    centroid_lat: float
    centroid_lon: float
    start_time: datetime | None
    end_time: datetime | None
    photo_count: int
    exif_city: str
    exif_country: str
    contains_chosen: bool


@dataclass(frozen=True, slots=True)
class _ResolvedStop:
    """Human-readable day-route stop after reverse geocoding and adjacent deduplication."""

    label: str
    start_time: datetime | None
    end_time: datetime | None
    photo_count: int


@dataclass(frozen=True)
class ModifierBundle:
    """Complete prepared modifier set for one digest generation run."""

    selected_kinds: tuple[ModifierKind, ...]
    payloads: tuple[ModifierPayload, ...]
    photo: DigestPhoto | None = None
    extra_cities: tuple[CityTarget, ...] = ()

    @property
    def active_kind_values(self) -> tuple[str, ...]:
        """Returns string identifiers of modifiers that yielded concrete payloads."""
        return tuple(item.kind.value for item in self.payloads)

    def describe_for_progress(self) -> str:
        """Returns a concise human-readable Russian summary for live admin status updates."""
        if not self.payloads:
            return "без доп. модификаторов"
        labels = [
            item.summary_label if item.summary_label else item.heading.lower()
            for item in self.payloads
        ]
        return ", ".join(labels)

    def to_prompt_lines(self) -> list[str]:
        """Formats all prepared modifier blocks as clean Russian context sections."""
        if not self.payloads:
            return []
        lines: list[str] = [
            "",
            "Выбранные тематические модификаторы для этого дайджеста "
            "(каждый раскрой отдельным содержательным блоком):",
        ]
        for item in self.payloads:
            lines.append(f"- [{item.heading}] {item.fact_line}")
        return lines


def extract_recent_modifier_sets(weather_json_blobs: list[str]) -> list[frozenset[ModifierKind]]:
    """Extracts previously used modifier sets from `DailyDigest.weather_json` blobs."""
    history: list[frozenset[ModifierKind]] = []
    for raw in weather_json_blobs:
        try:
            parsed = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        raw_mods = parsed.get("modifiers")
        if not isinstance(raw_mods, list):
            continue
        kinds: set[ModifierKind] = set()
        for entry in raw_mods:
            if isinstance(entry, str):
                try:
                    kinds.add(ModifierKind(entry))
                except ValueError:
                    continue
        if kinds:
            history.append(frozenset(kinds))
    return history


def extract_recent_immich_ids(weather_json_blobs: list[str]) -> frozenset[str]:
    """Extracts recently shown Immich asset IDs from `DailyDigest.weather_json` blobs."""
    asset_ids: set[str] = set()
    for raw in weather_json_blobs:
        try:
            parsed = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        raw_id = parsed.get("immich_asset_id")
        if isinstance(raw_id, str) and raw_id.strip():
            asset_ids.add(raw_id.strip())
    return frozenset(asset_ids)


def _format_place_from_levels(
    *,
    levels: list[PlaceLevel],
    exif_city: str,
    exif_country: str,
) -> str:
    """Builds a concise Russian place label from Nominatim hierarchy or EXIF fallback."""
    if levels:
        return ", ".join(level.label for level in levels[:2])
    exif_parts = [part for part in (exif_city, exif_country) if part]
    return ", ".join(exif_parts)


def format_russian_date(value: date) -> str:
    """Formats a calendar date as `14 июля 2024 (воскресенье)`."""
    weekday = WEEKDAYS_RU[value.weekday()]
    month_name = MONTHS_GENITIVE_RU[value.month - 1]
    return f"{value.day} {month_name} {value.year} ({weekday})"


def _shuffled_copy(items: list[ModifierKind]) -> list[ModifierKind]:
    """Returns a cryptographically shuffled copy of `items` using Fisher-Yates."""
    shuffled = list(items)
    for idx in range(len(shuffled) - 1, 0, -1):
        swap_idx = secrets.randbelow(idx + 1)
        shuffled[idx], shuffled[swap_idx] = shuffled[swap_idx], shuffled[idx]
    return shuffled


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in meters between two WGS84 points."""
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    sin_lat = math.sin(d_lat / 2.0)
    sin_lon = math.sin(d_lon / 2.0)
    a = sin_lat * sin_lat + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * sin_lon * sin_lon
    return 2.0 * _EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _wall_clock_key(item: ImmichAsset) -> tuple[bool, datetime, str]:
    """Returns a timezone-agnostic chronological sort key for same-day album assets."""
    if item.shot_at is None:
        return (True, datetime.max, item.asset_id)
    return (False, item.shot_at.replace(tzinfo=None), item.asset_id)


def _finalize_stop(
    cluster: list[tuple[ImmichAsset, float, float]],
    *,
    chosen_id: str,
) -> _DayRouteStop:
    """Aggregates one GPS cluster into an immutable `_DayRouteStop`."""
    count = len(cluster)
    mean_lat = sum(lat for _, lat, _ in cluster) / count
    mean_lon = sum(lon for _, _, lon in cluster) / count
    times = [asset.shot_at for asset, _, _ in cluster if asset.shot_at is not None]
    exif_city = next((asset.exif_city for asset, _, _ in cluster if asset.exif_city), "")
    exif_country = next((asset.exif_country for asset, _, _ in cluster if asset.exif_country), "")
    return _DayRouteStop(
        centroid_lat=mean_lat,
        centroid_lon=mean_lon,
        start_time=times[0] if times else None,
        end_time=times[-1] if times else None,
        photo_count=count,
        exif_city=exif_city,
        exif_country=exif_country,
        contains_chosen=any(asset.asset_id == chosen_id for asset, _, _ in cluster),
    )


def _select_key_stops(stops: list[_DayRouteStop]) -> list[_DayRouteStop]:
    """Caps route stops to `_MAX_ROUTE_STOPS`, preserving chosen stop and chronological order."""
    if len(stops) <= _MAX_ROUTE_STOPS:
        return stops
    chosen_indices = [idx for idx, stop in enumerate(stops) if stop.contains_chosen]
    remaining_indices = [idx for idx in range(len(stops)) if idx not in chosen_indices]
    remaining_indices.sort(key=lambda idx: (-stops[idx].photo_count, idx))
    keep_indices = sorted((chosen_indices + remaining_indices)[:_MAX_ROUTE_STOPS])
    return [stops[idx] for idx in keep_indices]


def cluster_day_stay_points(
    assets: tuple[ImmichAsset, ...],
    *,
    chosen: ImmichAsset,
) -> list[_DayRouteStop]:
    """Clusters all same-day GPS album assets into chronological stay-point stops (~500 m)."""
    if chosen.shot_date is None:
        return []
    same_day_gps: list[tuple[ImmichAsset, float, float]] = [
        (item, item.lat, item.lon)
        for item in assets
        if item.shot_date == chosen.shot_date and item.lat is not None and item.lon is not None
    ]
    if not same_day_gps:
        return []
    same_day_gps.sort(key=lambda entry: _wall_clock_key(entry[0]))

    stops: list[_DayRouteStop] = []
    current: list[tuple[ImmichAsset, float, float]] = [same_day_gps[0]]
    sum_lat = same_day_gps[0][1]
    sum_lon = same_day_gps[0][2]

    for entry in same_day_gps[1:]:
        _, lat, lon = entry
        centroid_lat = sum_lat / len(current)
        centroid_lon = sum_lon / len(current)
        if haversine_meters(centroid_lat, centroid_lon, lat, lon) <= _STAY_POINT_RADIUS_M:
            current.append(entry)
            sum_lat += lat
            sum_lon += lon
        else:
            stops.append(_finalize_stop(current, chosen_id=chosen.asset_id))
            current = [entry]
            sum_lat = lat
            sum_lon = lon

    stops.append(_finalize_stop(current, chosen_id=chosen.asset_id))
    return _select_key_stops(stops)


def _merge_adjacent_resolved_stops(resolved: list[_ResolvedStop]) -> list[_ResolvedStop]:
    """Merges consecutive stops that resolved to the same place label."""
    if not resolved:
        return []
    merged: list[_ResolvedStop] = [resolved[0]]
    for item in resolved[1:]:
        prev = merged[-1]
        if prev.label.casefold() == item.label.casefold():
            merged[-1] = _ResolvedStop(
                label=prev.label,
                start_time=prev.start_time if prev.start_time is not None else item.start_time,
                end_time=item.end_time if item.end_time is not None else prev.end_time,
                photo_count=prev.photo_count + item.photo_count,
            )
        else:
            merged.append(item)
    return merged


def _format_resolved_stop(stop: _ResolvedStop) -> str:
    """Formats one stop as `HH:MM-HH:MM: Place (N photos)` without raw coordinates."""
    time_part = ""
    if stop.start_time is not None and stop.end_time is not None:
        t1 = stop.start_time.strftime("%H:%M")
        t2 = stop.end_time.strftime("%H:%M")
        time_part = f"{t1}–{t2}" if t1 != t2 else t1
    elif stop.start_time is not None:
        time_part = stop.start_time.strftime("%H:%M")
    prefix = f"{time_part}: " if time_part else ""
    return f"{prefix}{stop.label} ({stop.photo_count} фото)"


class ModifierOrchestrator:
    """Selects 2-3 modifiers per digest with anti-repeat, backfill, and unified city targets."""

    def __init__(
        self,
        *,
        world_cities: WorldCityCatalog | None = None,
        climate_client: ClimateAnomalyClient | None = None,
        immich_client: ImmichClient | None = None,
        immich_album_id: str = "",
        reverse_geocoder: ReverseGeocoderClient | None = None,
        search_enabled: bool = True,
        min_modifiers: int = _MIN_MODIFIERS_PER_DIGEST,
        max_modifiers: int = _MAX_MODIFIERS_PER_DIGEST,
        geocode_delay_sec: float = _DEFAULT_GEOCODE_DELAY_SEC,
    ) -> None:
        self._world_cities = world_cities
        self._climate = climate_client
        self._immich = immich_client
        self._immich_album_id = immich_album_id.strip()
        self._reverse_geocoder = reverse_geocoder
        self._search_enabled = search_enabled
        self._min_modifiers = max(1, min_modifiers)
        self._max_modifiers = max(self._min_modifiers, max_modifiers)
        self._geocode_delay_sec = max(0.0, geocode_delay_sec)
        self._recent_zones: deque[ClimateZone] = deque(maxlen=_RECENT_ZONES_WINDOW)
        self._recent_countries: deque[str] = deque(maxlen=_RECENT_COUNTRIES_WINDOW)
        self._recent_immich_ids: deque[str] = deque(maxlen=_RECENT_IMMICH_IDS_WINDOW)

    def available_modifiers(self) -> tuple[ModifierKind, ...]:
        """Returns all modifiers whose backing clients and preconditions are satisfied."""
        available: list[ModifierKind] = []
        if self._world_cities is not None:
            available.append(ModifierKind.WORLD_CITY)
        if self._search_enabled:
            available.append(ModifierKind.EARTH_NEWS)
            available.append(ModifierKind.THIS_DAY_IN_HISTORY)
        if self._immich is not None and self._immich_album_id:
            available.append(ModifierKind.IMMICH_MEMORY)
        return tuple(available)

    def select_modifiers(
        self,
        *,
        available: tuple[ModifierKind, ...],
        recent_sets: list[frozenset[ModifierKind]],
        exclude_kinds: frozenset[ModifierKind] = frozenset(),
    ) -> tuple[ModifierKind, ...]:
        """Randomly picks 2-3 modifiers excluding same-day repeats and immediate combinations."""
        if not available:
            return ()
        preferred_pool = [kind for kind in available if kind not in exclude_kinds]
        pool = preferred_pool if len(preferred_pool) >= self._min_modifiers else list(available)

        upper = min(len(pool), self._max_modifiers)
        lower = min(len(pool), self._min_modifiers)
        target_count = lower if lower == upper else lower + secrets.randbelow(upper - lower + 1)

        last_set = recent_sets[0] if recent_sets else frozenset()
        best_pick: tuple[ModifierKind, ...] = ()
        for _ in range(6):
            candidate = tuple(_shuffled_copy(pool)[:target_count])
            best_pick = candidate
            if frozenset(candidate) != last_set or len(pool) <= target_count:
                break
        return best_pick

    def _prepare_world_city(self) -> _ModifierRunOutcome | None:
        if self._world_cities is None:
            return None
        city = self._world_cities.pick_random_city(
            exclude_zones=frozenset(self._recent_zones),
            exclude_countries=frozenset(self._recent_countries),
        )
        zone = classify_climate_zone(city)
        self._recent_zones.append(zone)
        self._recent_countries.append(city.country_code)

        elev_part = f", высота {city.elevation_m} м" if city.elevation_m is not None else ""
        extra_meta = (
            f"страна {city.country_code}, зона {zone.value}, "
            f"{round(city.lat, 2)}°, {round(city.lon, 2)}°, "
            f"население {city.population}{elev_part}"
        )
        fact_line = (
            f"{city.name} ({extra_meta}) — полная погода и показатели среды переданы "
            "в общем списке городов выше. Сделай прицельный запрос через `search_web` "
            "(название населённого пункта + страна/регион) по энциклопедическим, географическим "
            "или официальным региональным источникам и найди живую достоверную особенность "
            "именно этого места (отсеивая одноимённые города)."
        )
        payload = ModifierPayload(
            kind=ModifierKind.WORLD_CITY,
            heading="Точка мира",
            fact_line=fact_line,
            summary_label=f"город мира: {city.name} ({city.country_code})",
        )
        city_target = CityTarget(
            label=city.name,
            lat=city.lat,
            lon=city.lon,
            query_city=None,
            role="world_city",
            extra_meta=extra_meta,
        )
        return _ModifierRunOutcome(payload=payload, city_target=city_target)

    def _build_earth_news_assignment(self, *, target_date: date) -> _ModifierRunOutcome:
        month_ru = MONTHS_GENITIVE_RU[target_date.month - 1]
        payload = ModifierPayload(
            kind=ModifierKind.EARTH_NEWS,
            heading="Наука о Земле",
            fact_line=(
                f"Найди самостоятельно через `search_web` свежую достоверную научную новость "
                f"(актуальную на {month_ru} {target_date.year}) из области наук о Земле, "
                "географии, картографии, климата, океанов, геологии или спутниковых наблюдений. "
                "Правило источников: опирайся на научные журналы, научные редакции, институты, "
                "университеты и профильные космические/геофизические агентства; игнорируй блоги "
                "и кликбейт без проверяемых цифр и дат."
            ),
            summary_label="наука о Земле (поиск LLM)",
        )
        return _ModifierRunOutcome(payload=payload)

    def _build_history_assignment(self, *, target_date: date) -> _ModifierRunOutcome:
        month_ru = MONTHS_GENITIVE_RU[target_date.month - 1]
        day_label = f"{target_date.day} {month_ru}"
        payload = ModifierPayload(
            kind=ModifierKind.THIS_DAY_IN_HISTORY,
            heading="Этот день в истории",
            fact_line=(
                f"Найди самостоятельно через `search_web` достоверные исторические события, "
                f"произошедшие строго {day_label}, по энциклопедическим и историческим хроникам. "
                "Выбери одно светлое или любопытное событие (наука, география, открытия, культура) "
                "с точно подтверждённым годом и фактами из сниппетов."
            ),
            summary_label=f"день в истории: {day_label} (поиск LLM)",
        )
        return _ModifierRunOutcome(payload=payload)

    async def _resolve_day_route_summary(
        self,
        *,
        stops: list[_DayRouteStop],
        anchor_stop: _DayRouteStop | None,
        anchor_label: str,
        same_day_total: int,
        chosen_has_gps: bool,
    ) -> str:
        """Reverse-geocodes at most 4 day stops (reusing anchor geocode) into a compact route."""
        if not stops:
            return ""
        resolved: list[_ResolvedStop] = []
        for stop in stops:
            reuses_anchor = (stop.contains_chosen and chosen_has_gps) or (
                anchor_stop is not None and stop == anchor_stop
            )
            if reuses_anchor:
                label = anchor_label
            elif self._reverse_geocoder is not None:
                if self._geocode_delay_sec > 0.0:
                    await asyncio.sleep(self._geocode_delay_sec)
                levels = await self._reverse_geocoder.reverse_levels(
                    lat=stop.centroid_lat,
                    lon=stop.centroid_lon,
                )
                label = _format_place_from_levels(
                    levels=levels,
                    exif_city=stop.exif_city,
                    exif_country=stop.exif_country,
                )
            else:
                label = _format_place_from_levels(
                    levels=[],
                    exif_city=stop.exif_city,
                    exif_country=stop.exif_country,
                )
            if label:
                resolved.append(
                    _ResolvedStop(
                        label=label,
                        start_time=stop.start_time,
                        end_time=stop.end_time,
                        photo_count=stop.photo_count,
                    )
                )

        merged = _merge_adjacent_resolved_stops(resolved)
        if not merged or (len(merged) == 1 and same_day_total <= 1 and chosen_has_gps):
            return ""
        parts = [_format_resolved_stop(stop) for stop in merged]
        return f"маршрут этого дня по альбому ({same_day_total} фото): " + " → ".join(parts)

    async def _fetch_immich_memory(
        self,
        *,
        target_date: date,
        recent_asset_ids: frozenset[str],
    ) -> _ModifierRunOutcome | None:
        if self._immich is None or not self._immich_album_id:
            return None
        try:
            assets = await self._immich.list_album_images(self._immich_album_id)
        except ImmichClientError as exc:
            logger.warning("Modifier immich_memory album fetch failed: {}", exc)
            return None
        if not assets:
            logger.warning("Modifier immich_memory album '{}' returned 0 images", self._immich_album_id)
            return None

        excluded = recent_asset_ids | frozenset(self._recent_immich_ids)
        pool = [item for item in assets if item.asset_id not in excluded]
        chosen = (pool if pool else list(assets))[secrets.randbelow(len(pool) if pool else len(assets))]

        chosen_has_gps = chosen.lat is not None and chosen.lon is not None
        day_stops = cluster_day_stay_points(assets, chosen=chosen)
        anchor_stop: _DayRouteStop | None = None
        anchor_lat = chosen.lat
        anchor_lon = chosen.lon
        if not chosen_has_gps and day_stops:
            anchor_stop = max(day_stops, key=lambda item: item.photo_count)
            anchor_lat = anchor_stop.centroid_lat
            anchor_lon = anchor_stop.centroid_lon

        preview_task = self._immich.download_photo(chosen.asset_id)
        geo_task = (
            self._reverse_geocoder.reverse_levels(lat=anchor_lat, lon=anchor_lon)
            if self._reverse_geocoder is not None and anchor_lat is not None and anchor_lon is not None
            else asyncio.sleep(0, result=[])
        )
        hist_task = (
            self._climate.fetch_day_weather(
                lat=anchor_lat,
                lon=anchor_lon,
                target_date=chosen.shot_date,
                today=target_date,
            )
            if self._climate is not None
            and anchor_lat is not None
            and anchor_lon is not None
            and chosen.shot_date is not None
            else asyncio.sleep(0, result=None)
        )
        preview_res, geo_res, hist_res = await asyncio.gather(
            preview_task,
            geo_task,
            hist_task,
            return_exceptions=True,
        )
        if not isinstance(preview_res, bytes):
            logger.warning("Modifier immich_memory photo failed for asset '{}': {}", chosen.asset_id, preview_res)
            return None

        levels: list[PlaceLevel] = geo_res if isinstance(geo_res, list) else []
        fallback_city = chosen.exif_city if chosen.exif_city else (anchor_stop.exif_city if anchor_stop else "")
        fallback_country = (
            chosen.exif_country if chosen.exif_country else (anchor_stop.exif_country if anchor_stop else "")
        )
        place_label = _format_place_from_levels(
            levels=levels,
            exif_city=fallback_city,
            exif_country=fallback_country,
        )
        same_day_total = (
            sum(1 for item in assets if item.shot_date == chosen.shot_date)
            if chosen.shot_date is not None
            else 1
        )
        day_route = await self._resolve_day_route_summary(
            stops=day_stops,
            anchor_stop=anchor_stop,
            anchor_label=place_label,
            same_day_total=same_day_total,
            chosen_has_gps=chosen_has_gps,
        )
        self._recent_immich_ids.append(chosen.asset_id)

        return self._assemble_immich_outcome(
            chosen=chosen,
            image_bytes=preview_res,
            place_label=place_label,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            hist_weather=hist_res if isinstance(hist_res, HistoricalDayWeather) else None,
            day_route=day_route,
        )

    def _assemble_immich_outcome(
        self,
        *,
        chosen: ImmichAsset,
        image_bytes: bytes,
        place_label: str,
        anchor_lat: float | None,
        anchor_lon: float | None,
        hist_weather: HistoricalDayWeather | None,
        day_route: str,
    ) -> _ModifierRunOutcome:
        facts: list[str] = [
            "К этому дайджесту прикреплено общее фото из альбома Immich "
            "(изображение передано тебе напрямую — опирайся на то, что реально видно в кадре)"
        ]
        caption_parts: list[str] = []
        if chosen.shot_date is not None:
            facts.append(f"дата съёмки: {format_russian_date(chosen.shot_date)}")
            caption_parts.append(chosen.shot_date.strftime("%d.%m.%Y"))
        if chosen.shot_at is not None:
            facts.append(f"время съёмки: {chosen.shot_at.strftime('%H:%M')}")
        if place_label:
            facts.append(f"место: {place_label}")
            caption_parts.append(place_label)
        if day_route:
            facts.append(day_route)
        if hist_weather is not None:
            facts.append(f"погода в день съёмки: {hist_weather.to_russian_summary()}")
        if chosen.description:
            facts.append(f"подпись в альбоме: {chosen.description}")

        caption = html.escape("📸 " + " · ".join(caption_parts)) if caption_parts else ""
        summary_place = place_label if place_label else "альбом Immich"
        payload = ModifierPayload(
            kind=ModifierKind.IMMICH_MEMORY,
            heading="Фотовоспоминание (общий снимок прикреплён к дайджесту)",
            fact_line="; ".join(facts),
            summary_label=f"фото Immich ({summary_place})",
        )
        photo = DigestPhoto(
            asset_id=chosen.asset_id,
            image_bytes=image_bytes,
            filename=f"memory_{chosen.asset_id[:8]}.jpg",
            caption=caption,
        )
        city_target: CityTarget | None = None
        if anchor_lat is not None and anchor_lon is not None and place_label:
            city_target = CityTarget(
                label=place_label,
                lat=anchor_lat,
                lon=anchor_lon,
                query_city=None,
                role="immich_memory",
                extra_meta="место съёмки фотовоспоминания",
            )
        return _ModifierRunOutcome(payload=payload, photo=photo, city_target=city_target)

    async def _run_modifier(
        self,
        kind: ModifierKind,
        *,
        target_date: date,
        recent_immich_ids: frozenset[str],
    ) -> _ModifierRunOutcome | None:
        if kind is ModifierKind.WORLD_CITY:
            return self._prepare_world_city()
        if kind is ModifierKind.EARTH_NEWS:
            return self._build_earth_news_assignment(target_date=target_date)
        if kind is ModifierKind.THIS_DAY_IN_HISTORY:
            return self._build_history_assignment(target_date=target_date)
        return await self._fetch_immich_memory(
            target_date=target_date,
            recent_asset_ids=recent_immich_ids,
        )

    async def prefetch_bundle(
        self,
        *,
        target_date: date,
        recent_weather_json: list[str],
        exclude_kinds: frozenset[ModifierKind] = frozenset(),
    ) -> ModifierBundle:
        """Selects 2-3 modifiers, prepares them concurrently, and backfills any failed slots."""
        available = self.available_modifiers()
        recent_sets = extract_recent_modifier_sets(recent_weather_json)
        recent_immich_ids = extract_recent_immich_ids(recent_weather_json)
        selected = self.select_modifiers(
            available=available,
            recent_sets=recent_sets,
            exclude_kinds=exclude_kinds,
        )
        if not selected:
            return ModifierBundle(selected_kinds=(), payloads=())

        target_count = len(selected)
        tasks = [
            self._run_modifier(
                kind,
                target_date=target_date,
                recent_immich_ids=recent_immich_ids,
            )
            for kind in selected
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        payloads: list[ModifierPayload] = []
        extra_cities: list[CityTarget] = []
        photo: DigestPhoto | None = None
        for kind, result in zip(selected, raw_results, strict=True):
            if isinstance(result, _ModifierRunOutcome):
                payloads.append(result.payload)
                if result.photo is not None:
                    photo = result.photo
                if result.city_target is not None:
                    extra_cities.append(result.city_target)
            elif isinstance(result, BaseException):
                logger.warning("Modifier '{}' pre-fetch failed: {}", kind.value, result)
            else:
                logger.warning("Modifier '{}' returned empty payload", kind.value)

        if len(payloads) < target_count:
            remaining_pool = [
                kind for kind in available if kind not in selected and kind not in exclude_kinds
            ]
            if not remaining_pool:
                remaining_pool = [kind for kind in available if kind not in selected]
            for candidate in _shuffled_copy(remaining_pool):
                if len(payloads) >= target_count:
                    break
                backup_res = await self._run_modifier(
                    candidate,
                    target_date=target_date,
                    recent_immich_ids=recent_immich_ids,
                )
                if isinstance(backup_res, _ModifierRunOutcome):
                    logger.info("Backfilled failed modifier slot with '{}'", candidate.value)
                    payloads.append(backup_res.payload)
                    if backup_res.photo is not None:
                        photo = backup_res.photo
                    if backup_res.city_target is not None:
                        extra_cities.append(backup_res.city_target)

        logger.info(
            "ModifierOrchestrator selected={} fetched={} extra_cities={} photo={}",
            [k.value for k in selected],
            [p.kind.value for p in payloads],
            [c.label for c in extra_cities],
            photo.asset_id if photo is not None else None,
        )
        return ModifierBundle(
            selected_kinds=selected,
            payloads=tuple(payloads),
            photo=photo,
            extra_cities=tuple(extra_cities),
        )
