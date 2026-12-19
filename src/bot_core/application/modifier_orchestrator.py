"""Algorithmic digest modifier orchestrator (2-3 modifiers per digest with anti-repeat & backfill).

Responsibility:
    Randomly selects 2-3 thematic modifiers per digest with anti-repeat cooldown
    (using both recent DB history and bounded in-process state), concurrently
    prepares only non-searchable local/numerical data BEFORE invoking the LLM
    (GeoNames + OpenWeather for `world_city`, Open-Meteo 30-year normal for
    `climate_anomaly`, Immich original photo + EXIF/Nominatim/historical weather
    for `immich_memory`), and emits clean search assignments for `earth_news` and
    `this_day_in_history` so the Planner LLM owns all web search via `search_web`.

Invariants:
    - Zero automated Wikipedia/RSS/OnThisDay scraping in Python; the Planner LLM
      searches the web itself via `search_web` under strict prompt rules.
    - Backfill guarantee: if a selected upstream modifier fails, the orchestrator
      logs a WARNING and backfills from remaining available modifiers to preserve
      the target count (2-3) whenever possible.
    - Zero module-level mutable state (`NO-GLOBAL-MUTABLE-STATE`).

Dependencies:
    asyncio, collections, dataclasses, datetime, enum, html, json, secrets, typing,
    loguru, bot_core.infrastructure.clients.*.

Extension Point:
    Register Phase 2B (`science_map`) and Phase 3 (`comfy_postcard`) modifiers here
    as additional `ModifierKind` branches.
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
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherSnapshot,
)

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
class ModifierBundle:
    """Complete prepared modifier set for one digest generation run."""

    selected_kinds: tuple[ModifierKind, ...]
    payloads: tuple[ModifierPayload, ...]
    photo: DigestPhoto | None = None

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
    """Selects 2-3 modifiers per digest with anti-repeat, backfill, and LLM-owned web search."""

    def __init__(
        self,
        *,
        weather_client: OpenWeatherClient,
        world_cities: WorldCityCatalog | None = None,
        climate_client: ClimateAnomalyClient | None = None,
        immich_client: ImmichClient | None = None,
        immich_album_id: str = "",
        reverse_geocoder: ReverseGeocoderClient | None = None,
        search_enabled: bool = True,
        min_modifiers: int = _MIN_MODIFIERS_PER_DIGEST,
        max_modifiers: int = _MAX_MODIFIERS_PER_DIGEST,
    ) -> None:
        self._weather = weather_client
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

    def available_modifiers(self, *, has_current_coords: bool) -> tuple[ModifierKind, ...]:
        """Returns all modifiers whose backing clients and preconditions are satisfied."""
        available: list[ModifierKind] = []
        if self._world_cities is not None:
            available.append(ModifierKind.WORLD_CITY)
        if self._climate is not None and has_current_coords:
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
    ) -> tuple[ModifierKind, ...]:
        """Randomly picks 2-3 modifiers avoiding immediate repetition of the last combination."""
        if not available:
            return ()
        upper = min(len(available), self._max_modifiers)
        lower = min(len(available), self._min_modifiers)
        target_count = lower if lower == upper else lower + secrets.randbelow(upper - lower + 1)

        pool = list(available)
        last_set = recent_sets[0] if recent_sets else frozenset()

        best_pick: tuple[ModifierKind, ...] = ()
        for _ in range(6):
            candidate = tuple(_shuffled_copy(pool)[:target_count])
            best_pick = candidate
            if frozenset(candidate) != last_set or len(available) <= target_count:
                break
        return best_pick

    async def _fetch_world_city(self) -> ModifierPayload | None:
        if self._world_cities is None:
            return None
        city = self._world_cities.pick_random_city(
            exclude_zones=frozenset(self._recent_zones),
            exclude_countries=frozenset(self._recent_countries),
        )
        zone = classify_climate_zone(city)
        self._recent_zones.append(zone)
        self._recent_countries.append(city.country_code)

        try:
            weather_res = await self._weather.get_by_coords(
                lat=city.lat,
                lon=city.lon,
                label=city.name,
            )
            weather_line = weather_res.to_prompt_line()
        except WeatherClientError as exc:
            logger.warning("Modifier world_city weather failed for '{}': {}", city.name, exc)
            weather_line = "данные погоды временно недоступны"

        elev_part = f", высота {city.elevation_m} м" if city.elevation_m is not None else ""
        fact_line = (
            f"{city.name} ({city.country_code}, зона {zone.value}, "
            f"{round(city.lat, 2)}°, {round(city.lon, 2)}°, "
            f"население {city.population}{elev_part}): {weather_line}. "
            "Найди через `search_web` живой достоверный географический, природный или культурный "
            "факт именно про этот населённый пункт."
        )
        return ModifierPayload(
            kind=ModifierKind.WORLD_CITY,
            heading="Точка мира",
            fact_line=fact_line,
            summary_label=f"город мира: {city.name} ({city.country_code})",
        )

    async def _fetch_climate_anomaly(
        self,
        *,
        current_snap: WeatherSnapshot | None,
        target_date: date,
    ) -> ModifierPayload | None:
        if (
            self._climate is None
            or current_snap is None
            or current_snap.lat is None
            or current_snap.lon is None
        ):
            return None
        anomaly = await self._climate.get_temperature_anomaly(
            lat=current_snap.lat,
            lon=current_snap.lon,
            target_date=target_date,
            current_temp_c=float(current_snap.temp_c),
        )
        if anomaly is None:
            logger.warning(
                "Modifier climate_anomaly returned None for '{}' ({}, {})",
                current_snap.label,
                current_snap.lat,
                current_snap.lon,
            )
            return None
        sign = "+" if anomaly.delta_c >= 0 else ""
        return ModifierPayload(
            kind=ModifierKind.CLIMATE_ANOMALY,
            heading="Климатическая норма",
            fact_line=anomaly.to_fact_line(current_snap.label),
            summary_label=f"климат ({sign}{anomaly.delta_c:.1f}°C к норме)",
        )

    def _build_earth_news_assignment(self, *, target_date: date) -> ModifierPayload:
        month_ru = MONTHS_GENITIVE_RU[target_date.month - 1]
        return ModifierPayload(
            kind=ModifierKind.EARTH_NEWS,
            heading="Наука о Земле",
            fact_line=(
                f"Найди самостоятельно через `search_web` свежую достоверную научную новость "
                f"(актуальную на {month_ru} {target_date.year}) из области наук о Земле, "
                "географии, картографии, климата, океанов или космических наблюдений за планетой; "
                "выбери самую интересную и проверь ключевые факты и цифры по сниппетам."
            ),
            summary_label="наука о Земле (поиск LLM)",
        )

    def _build_history_assignment(self, *, target_date: date) -> ModifierPayload:
        month_ru = MONTHS_GENITIVE_RU[target_date.month - 1]
        day_label = f"{target_date.day} {month_ru}"
        return ModifierPayload(
            kind=ModifierKind.THIS_DAY_IN_HISTORY,
            heading="Этот день в истории",
            fact_line=(
                f"Найди самостоятельно через `search_web` достоверные исторические события, "
                f"произошедшие именно {day_label}, и выбери одно светлое или любопытное событие "
                "(наука, география, открытия, культура) с точным годом и подтверждённой сутью."
            ),
            summary_label=f"день в истории: {day_label} (поиск LLM)",
        )

    async def _fetch_immich_memory(
        self,
        *,
        target_date: date,
        recent_asset_ids: frozenset[str],
    ) -> tuple[ModifierPayload, DigestPhoto] | None:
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
        return payload, photo

    async def _run_modifier(
        self,
        kind: ModifierKind,
        *,
        current_snap: WeatherSnapshot | None,
        target_date: date,
        recent_immich_ids: frozenset[str],
    ) -> ModifierPayload | tuple[ModifierPayload, DigestPhoto] | None:
        if kind is ModifierKind.WORLD_CITY:
            return await self._fetch_world_city()
        if kind is ModifierKind.CLIMATE_ANOMALY:
            return await self._fetch_climate_anomaly(
                current_snap=current_snap,
                target_date=target_date,
            )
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
        current_snap: WeatherSnapshot | None,
        target_date: date,
        recent_weather_json: list[str],
    ) -> ModifierBundle:
        """Selects 2-3 modifiers, prepares them concurrently, and backfills any failed slots."""
        has_coords = (
            current_snap is not None
            and current_snap.lat is not None
            and current_snap.lon is not None
        )
        available = self.available_modifiers(has_current_coords=has_coords)
        recent_sets = extract_recent_modifier_sets(recent_weather_json)
        recent_immich_ids = extract_recent_immich_ids(recent_weather_json)
        selected = self.select_modifiers(available=available, recent_sets=recent_sets)
        if not selected:
            return ModifierBundle(selected_kinds=(), payloads=())

        target_count = len(selected)
        tasks = [
            self._run_modifier(
                kind,
                current_snap=current_snap,
                target_date=target_date,
                recent_immich_ids=recent_immich_ids,
            )
            for kind in selected
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        payloads: list[ModifierPayload] = []
        photo: DigestPhoto | None = None
        for kind, result in zip(selected, raw_results, strict=True):
            if isinstance(result, ModifierPayload):
                payloads.append(result)
            elif isinstance(result, tuple):
                mod_payload, mod_photo = result
                payloads.append(mod_payload)
                photo = mod_photo
            elif isinstance(result, BaseException):
                logger.warning("Modifier '{}' pre-fetch failed: {}", kind.value, result)
            else:
                logger.warning("Modifier '{}' returned empty payload", kind.value)

        # Backfill any failed slots from unused available modifiers so target_count (2-3) holds.
        if len(payloads) < target_count:
            remaining = _shuffled_copy([kind for kind in available if kind not in selected])
            for candidate in remaining:
                if len(payloads) >= target_count:
                    break
                backup_res = await self._run_modifier(
                    candidate,
                    current_snap=current_snap,
                    target_date=target_date,
                    recent_immich_ids=recent_immich_ids,
                )
                if isinstance(backup_res, ModifierPayload):
                    logger.info("Backfilled failed modifier slot with '{}'", candidate.value)
                    payloads.append(backup_res)
                elif isinstance(backup_res, tuple):
                    mod_payload, mod_photo = backup_res
                    logger.info("Backfilled failed modifier slot with '{}'", candidate.value)
                    payloads.append(mod_payload)
                    photo = mod_photo

        logger.info(
            "ModifierOrchestrator selected={} fetched={} photo={}",
            [k.value for k in selected],
            [p.kind.value for p in payloads],
            photo.asset_id if photo is not None else None,
        )
        return ModifierBundle(selected_kinds=selected, payloads=tuple(payloads), photo=photo)
