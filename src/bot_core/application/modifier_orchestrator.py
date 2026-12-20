"""Algorithmic digest modifier orchestrator (2-3 modifiers per digest with anti-repeat & backfill).

Responsibility:
    Randomly selects 2-3 thematic modifiers per digest with anti-repeat cooldown
    (including explicit `exclude_kinds` so evening digests never duplicate morning
    modifiers), prepares non-searchable local/media assets BEFORE invoking the LLM
    (GeoNames `world_city` target, Immich original photo + EXIF/Nominatim/historical
    weather), emits unified `CityTarget` entries so `DigestService` fetches equal
    weather/AQI/daylight/climate telemetry for ALL mentioned cities, and emits strict
    web-search assignments for `world_city`, `earth_news`, and `this_day_in_history`.

Invariants:
    - Zero automated Wikipedia/RSS/OnThisDay scraping in Python; the LLM agent
      searches the web itself via `search_web` under strict source rules.
    - Weather and 30-year climate anomaly telemetry are NOT fetched inside this
      orchestrator; instead `CityTarget` records and `include_climate_anomaly` are
      returned so `DigestService` fetches identical telemetry for every city.
    - Backfill guarantee: if a selected upstream modifier fails, the orchestrator
      logs a WARNING and backfills from remaining available modifiers.
    - Zero module-level mutable state (`NO-GLOBAL-MUTABLE-STATE`).

Dependencies:
    asyncio, collections, dataclasses, datetime, enum, html, json, secrets, typing,
    loguru, bot_core.infrastructure.clients.*.

Extension Point:
    Register new `ModifierKind` branches here and handle them in `_run_modifier`.
"""

from __future__ import annotations

import asyncio
import html
import json
import secrets
from collections import deque
from dataclasses import dataclass
from datetime import date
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
    CLIMATE_ANOMALY = "climate_anomaly"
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


@dataclass(frozen=True)
class ModifierBundle:
    """Complete prepared modifier set for one digest generation run."""

    selected_kinds: tuple[ModifierKind, ...]
    payloads: tuple[ModifierPayload, ...]
    photo: DigestPhoto | None = None
    extra_cities: tuple[CityTarget, ...] = ()
    include_climate_anomaly: bool = False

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


def _format_immich_place(
    *,
    levels: list[PlaceLevel],
    asset: ImmichAsset,
) -> str:
    """Builds a concise Russian place label from Nominatim hierarchy or EXIF fallback."""
    if levels:
        return ", ".join(level.label for level in levels[:2])
    exif_parts = [part for part in (asset.exif_city, asset.exif_country) if part]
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
    ) -> None:
        self._world_cities = world_cities
        self._climate = climate_client
        self._immich = immich_client
        self._immich_album_id = immich_album_id.strip()
        self._reverse_geocoder = reverse_geocoder
        self._search_enabled = search_enabled
        self._min_modifiers = max(1, min_modifiers)
        self._max_modifiers = max(self._min_modifiers, max_modifiers)
        self._recent_zones: deque[ClimateZone] = deque(maxlen=_RECENT_ZONES_WINDOW)
        self._recent_countries: deque[str] = deque(maxlen=_RECENT_COUNTRIES_WINDOW)
        self._recent_immich_ids: deque[str] = deque(maxlen=_RECENT_IMMICH_IDS_WINDOW)

    @property
    def climate_client(self) -> ClimateAnomalyClient | None:
        """Exposes the configured `ClimateAnomalyClient` for unified per-city anomaly queries."""
        return self._climate

    def available_modifiers(self, *, has_any_coords: bool) -> tuple[ModifierKind, ...]:
        """Returns all modifiers whose backing clients and preconditions are satisfied."""
        available: list[ModifierKind] = []
        if self._world_cities is not None:
            available.append(ModifierKind.WORLD_CITY)
        if self._climate is not None and has_any_coords:
            available.append(ModifierKind.CLIMATE_ANOMALY)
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

    def _build_climate_anomaly_marker(self) -> _ModifierRunOutcome | None:
        if self._climate is None:
            return None
        payload = ModifierPayload(
            kind=ModifierKind.CLIMATE_ANOMALY,
            heading="Климатическая норма",
            fact_line=(
                "30-летняя климатическая норма (1991–2020) и точное отклонение рассчитаны "
                "и переданы для каждого города в общем блоке погоды выше; опирайся на главный "
                "город и самые яркие климатические контрасты среди остальных упомянутых городов."
            ),
            summary_label="климат-аномалия (для всех городов)",
        )
        return _ModifierRunOutcome(payload=payload)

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
        if not pool:
            pool = list(assets)
        chosen = pool[secrets.randbelow(len(pool))]

        preview_task = self._immich.download_photo(chosen.asset_id)
        geo_task = (
            self._reverse_geocoder.reverse_levels(lat=chosen.lat, lon=chosen.lon)
            if self._reverse_geocoder is not None
            and chosen.lat is not None
            and chosen.lon is not None
            else asyncio.sleep(0, result=[])
        )
        hist_task = (
            self._climate.fetch_day_weather(
                lat=chosen.lat,
                lon=chosen.lon,
                target_date=chosen.shot_date,
                today=target_date,
            )
            if self._climate is not None
            and chosen.lat is not None
            and chosen.lon is not None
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
        place_label = _format_immich_place(levels=levels, asset=chosen)
        self._recent_immich_ids.append(chosen.asset_id)

        facts: list[str] = [
            "К этому дайджесту прикреплено общее фото из альбома Immich "
            "(изображение передано тебе напрямую — опирайся на то, что реально видно в кадре)"
        ]
        caption_parts: list[str] = []
        if chosen.shot_date is not None:
            facts.append(f"дата съёмки: {format_russian_date(chosen.shot_date)}")
            caption_parts.append(chosen.shot_date.strftime("%d.%m.%Y"))
        if place_label:
            facts.append(f"место: {place_label}")
            caption_parts.append(place_label)
        if chosen.lat is not None and chosen.lon is not None:
            facts.append(f"координаты: {round(chosen.lat, 4)}°, {round(chosen.lon, 4)}°")
        if isinstance(hist_res, HistoricalDayWeather):
            facts.append(f"погода в день съёмки: {hist_res.to_russian_summary()}")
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
            image_bytes=preview_res,
            filename=f"memory_{chosen.asset_id[:8]}.jpg",
            caption=caption,
        )
        city_target: CityTarget | None = None
        if chosen.lat is not None and chosen.lon is not None and place_label:
            city_target = CityTarget(
                label=place_label,
                lat=chosen.lat,
                lon=chosen.lon,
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
        if kind is ModifierKind.CLIMATE_ANOMALY:
            return self._build_climate_anomaly_marker()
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
        has_any_coords: bool,
        target_date: date,
        recent_weather_json: list[str],
        exclude_kinds: frozenset[ModifierKind] = frozenset(),
    ) -> ModifierBundle:
        """Selects 2-3 modifiers, prepares them concurrently, and backfills any failed slots."""
        available = self.available_modifiers(has_any_coords=has_any_coords)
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

        include_climate = any(p.kind is ModifierKind.CLIMATE_ANOMALY for p in payloads)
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
            include_climate_anomaly=include_climate,
        )
