"""Algorithmic digest modifier orchestrator (2-3 pre-fetched modifiers per digest with anti-repeat).

Responsibility:
    Randomly selects 2-3 thematic modifiers per digest with anti-repeat cooldown
    (using both recent DB history and bounded in-process state), concurrently
    pre-fetches all raw data BEFORE invoking the LLM, and returns a clean
    `ModifierBundle` ready for injection into the digest factual context.

Invariants:
    - All modifier data is pre-fetched BEFORE the LLM runs so the model never
      has to guess which modifier to invoke or drop world cities in favor of web search.
    - Graceful degradation: if a selected modifier's upstream API is unavailable,
      the remaining pre-fetched modifiers still populate the bundle cleanly.
    - Zero module-level mutable state (`NO-GLOBAL-MUTABLE-STATE`).

Dependencies:
    asyncio, collections, dataclasses, datetime, enum, json, secrets, typing, loguru,
    bot_core.infrastructure.clients.*.

Extension Point:
    Register Phase 2 (`immich_memory`, `science_map`) and Phase 3 (`comfy_postcard`)
    modifiers here as additional `ModifierKind` branches.
"""

from __future__ import annotations

import asyncio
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
from bot_core.infrastructure.clients.modifiers import (
    ClimateAnomalyClient,
    EarthNewsClient,
    OnThisDayClient,
    WikiSummaryClient,
)
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherSnapshot,
)
from bot_core.infrastructure.clients.searxng import SearchSnippet, SearxngClient, SearxngClientError

_MIN_MODIFIERS_PER_DIGEST: Final[int] = 2
_MAX_MODIFIERS_PER_DIGEST: Final[int] = 3
_NOTABLE_ELEVATION_M: Final[int] = 1500
_RECENT_ZONES_WINDOW: Final[int] = 2
_RECENT_COUNTRIES_WINDOW: Final[int] = 5
_RECENT_NEWS_TITLES_WINDOW: Final[int] = 12
_RECENT_HISTORY_KEYS_WINDOW: Final[int] = 12
_CITY_SEARCH_LIMIT: Final[int] = 3
_CITY_FACT_SNIPPET_MAX_CHARS: Final[int] = 150
_MAX_CITY_WEB_FACTS: Final[int] = 2


class ModifierKind(StrEnum):
    """Supported algorithmic digest modifiers."""

    WORLD_CITY = "world_city"
    CLIMATE_ANOMALY = "climate_anomaly"
    EARTH_NEWS = "earth_news"
    THIS_DAY_IN_HISTORY = "this_day_in_history"


@dataclass(frozen=True)
class ModifierPayload:
    """Single pre-fetched modifier fact block ready for LLM context injection."""

    kind: ModifierKind
    heading: str
    fact_line: str
    summary_label: str = ""


@dataclass(frozen=True)
class ModifierBundle:
    """Complete pre-fetched modifier set for one digest generation run."""

    selected_kinds: tuple[ModifierKind, ...]
    payloads: tuple[ModifierPayload, ...]

    @property
    def active_kind_values(self) -> tuple[str, ...]:
        """Returns string identifiers of modifiers that yielded concrete facts."""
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
        """Formats all pre-fetched modifier blocks as clean Russian context sections."""
        if not self.payloads:
            return []
        lines: list[str] = [
            "",
            "Предзагруженные тематические модификаторы для этого дайджеста "
            "(органично вплети эти факты в сообщение):",
        ]
        for item in self.payloads:
            lines.append(f"- [{item.heading}] {item.fact_line}")
        return lines


def _format_city_web_facts(snippets: tuple[SearchSnippet, ...]) -> str:
    """Formats up to 2 concise non-empty SearXNG snippets into a city facts suffix."""
    parts: list[str] = []
    for item in snippets:
        raw = item.snippet.strip() if item.snippet.strip() else item.title.strip()
        if not raw:
            continue
        compact = " ".join(raw.split())
        if len(compact) > _CITY_FACT_SNIPPET_MAX_CHARS:
            compact = compact[: _CITY_FACT_SNIPPET_MAX_CHARS - 1].rstrip(" ,;:-") + "…"
        parts.append(compact)
        if len(parts) >= _MAX_CITY_WEB_FACTS:
            break
    if not parts:
        return ""
    return " | Интересные факты: " + " ; ".join(parts)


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


class ModifierOrchestrator:
    """Selects 2-3 modifiers per digest with anti-repeat and pre-fetches all raw data concurrently."""

    def __init__(
        self,
        *,
        weather_client: OpenWeatherClient,
        world_cities: WorldCityCatalog | None = None,
        climate_client: ClimateAnomalyClient | None = None,
        earth_news_client: EarthNewsClient | None = None,
        wiki_client: WikiSummaryClient | None = None,
        on_this_day_client: OnThisDayClient | None = None,
        searxng_client: SearxngClient | None = None,
        min_modifiers: int = _MIN_MODIFIERS_PER_DIGEST,
        max_modifiers: int = _MAX_MODIFIERS_PER_DIGEST,
    ) -> None:
        self._weather = weather_client
        self._world_cities = world_cities
        self._climate = climate_client
        self._earth_news = earth_news_client
        self._wiki = wiki_client
        self._on_this_day = on_this_day_client
        self._searxng = searxng_client
        self._min_modifiers = max(1, min_modifiers)
        self._max_modifiers = max(self._min_modifiers, max_modifiers)
        self._recent_zones: deque[ClimateZone] = deque(maxlen=_RECENT_ZONES_WINDOW)
        self._recent_countries: deque[str] = deque(maxlen=_RECENT_COUNTRIES_WINDOW)
        self._recent_news_titles: deque[str] = deque(maxlen=_RECENT_NEWS_TITLES_WINDOW)
        self._recent_history_keys: deque[str] = deque(maxlen=_RECENT_HISTORY_KEYS_WINDOW)

    def available_modifiers(self, *, has_current_coords: bool) -> tuple[ModifierKind, ...]:
        """Returns all modifiers whose backing clients and preconditions are satisfied."""
        available: list[ModifierKind] = []
        if self._world_cities is not None:
            available.append(ModifierKind.WORLD_CITY)
        if self._climate is not None and has_current_coords:
            available.append(ModifierKind.CLIMATE_ANOMALY)
        if self._earth_news is not None:
            available.append(ModifierKind.EARTH_NEWS)
        if self._on_this_day is not None:
            available.append(ModifierKind.THIS_DAY_IN_HISTORY)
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

        # Prefer combinations that differ from the immediately preceding digest when possible.
        best_pick: tuple[ModifierKind, ...] = ()
        for _ in range(6):
            shuffled = list(pool)
            for idx in range(len(shuffled) - 1, 0, -1):
                swap_idx = secrets.randbelow(idx + 1)
                shuffled[idx], shuffled[swap_idx] = shuffled[swap_idx], shuffled[idx]
            candidate = tuple(shuffled[:target_count])
            best_pick = candidate
            if frozenset(candidate) != last_set or len(available) <= target_count:
                break
        return best_pick

    async def _search_city_facts(self, city_name: str, country_code: str) -> str:
        """Fail-safe SearXNG pre-fetch adding 1-2 cultural/geographic facts about a world city."""
        if self._searxng is None:
            return ""
        query = f"{city_name} {country_code} интересные факты география достопримечательности"
        try:
            snippets = await self._searxng.search(query, limit=_CITY_SEARCH_LIMIT)
        except SearxngClientError as exc:
            logger.debug("Modifier world_city SearXNG skipped for '{}': {}", city_name, exc)
            return ""
        return _format_city_web_facts(snippets)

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

        weather_task = self._weather.get_by_coords(
            lat=city.lat,
            lon=city.lon,
            label=city.name,
        )
        wiki_task = (
            self._wiki.get_summary(city.name)
            if self._wiki is not None
            else asyncio.sleep(0, result=None)
        )
        search_task = self._search_city_facts(city.name, city.country_code)

        weather_res, wiki_res, search_res = await asyncio.gather(
            weather_task,
            wiki_task,
            search_task,
            return_exceptions=True,
        )
        if isinstance(weather_res, WeatherSnapshot):
            weather_line = weather_res.to_prompt_line()
        else:
            if isinstance(weather_res, WeatherClientError):
                logger.debug("Modifier world_city weather skipped for '{}': {}", city.name, weather_res)
            weather_line = "данные погоды временно недоступны"

        wiki_part = (
            f" | Справка о месте: {wiki_res}"
            if isinstance(wiki_res, str) and wiki_res.strip()
            else ""
        )
        facts_part = search_res if isinstance(search_res, str) else ""

        elev_part = ""
        if city.elevation_m is not None and (
            city.elevation_m >= _NOTABLE_ELEVATION_M or city.elevation_m < 0
        ):
            elev_part = f", высота {city.elevation_m} м"

        fact_line = (
            f"{city.name} ({city.country_code}, зона {zone.value}, "
            f"{round(city.lat, 2)}°, {round(city.lon, 2)}°, "
            f"население {city.population}{elev_part}): {weather_line}{wiki_part}{facts_part}"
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
            return None
        sign = "+" if anomaly.delta_c >= 0 else ""
        return ModifierPayload(
            kind=ModifierKind.CLIMATE_ANOMALY,
            heading="Климатическая норма",
            fact_line=anomaly.to_fact_line(current_snap.label),
            summary_label=f"климат ({sign}{anomaly.delta_c:.1f}°C к норме)",
        )

    async def _fetch_earth_news(self) -> ModifierPayload | None:
        if self._earth_news is None:
            return None
        item = await self._earth_news.pick_recent_item(
            exclude_titles=frozenset(self._recent_news_titles),
        )
        if item is None:
            return None
        self._recent_news_titles.append(item.title)
        return ModifierPayload(
            kind=ModifierKind.EARTH_NEWS,
            heading="Наука о Земле",
            fact_line=item.to_fact_line(),
            summary_label=f"наука ({item.source})",
        )

    async def _fetch_this_day_in_history(self, *, target_date: date) -> ModifierPayload | None:
        if self._on_this_day is None:
            return None
        events = await self._on_this_day.sample_events(
            target_date,
            exclude_keys=frozenset(self._recent_history_keys),
        )
        if not events:
            return None
        for ev in events:
            self._recent_history_keys.append(ev.dedup_key)
        options_text = " | ".join(ev.to_fact_line() for ev in events)
        return ModifierPayload(
            kind=ModifierKind.THIS_DAY_IN_HISTORY,
            heading="Этот день в истории (выбери одно подходящее светлое или любопытное событие)",
            fact_line=options_text,
            summary_label=f"день в истории ({len(events)} кандидатов)",
        )

    async def prefetch_bundle(
        self,
        *,
        current_snap: WeatherSnapshot | None,
        target_date: date,
        recent_weather_json: list[str],
    ) -> ModifierBundle:
        """Selects 2-3 modifiers and concurrently pre-fetches all raw data before LLM."""
        has_coords = (
            current_snap is not None
            and current_snap.lat is not None
            and current_snap.lon is not None
        )
        available = self.available_modifiers(has_current_coords=has_coords)
        recent_sets = extract_recent_modifier_sets(recent_weather_json)
        selected = self.select_modifiers(available=available, recent_sets=recent_sets)
        if not selected:
            return ModifierBundle(selected_kinds=(), payloads=())

        tasks = []
        for kind in selected:
            if kind is ModifierKind.WORLD_CITY:
                tasks.append(self._fetch_world_city())
            elif kind is ModifierKind.CLIMATE_ANOMALY:
                tasks.append(
                    self._fetch_climate_anomaly(
                        current_snap=current_snap,
                        target_date=target_date,
                    )
                )
            elif kind is ModifierKind.EARTH_NEWS:
                tasks.append(self._fetch_earth_news())
            elif kind is ModifierKind.THIS_DAY_IN_HISTORY:
                tasks.append(self._fetch_this_day_in_history(target_date=target_date))

        raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        payloads: list[ModifierPayload] = []
        for kind, result in zip(selected, raw_results, strict=True):
            if isinstance(result, ModifierPayload):
                payloads.append(result)
            elif isinstance(result, BaseException):
                logger.warning("Modifier '{}' pre-fetch failed: {}", kind.value, result)

        logger.info(
            "ModifierOrchestrator selected={} fetched={}",
            [k.value for k in selected],
            [p.kind.value for p in payloads],
        )
        return ModifierBundle(selected_kinds=selected, payloads=tuple(payloads))
