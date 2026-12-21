"""Thematic DAG modifiers powered by dedicated isolated subagents and rich blocks.

Responsibility:
    Implements the 4 thematic `ModifierAdapter` plugins on top of `ArtifactBus`:
    - `WorldCityModifier` (`world_city`): GeoNames pick + geography subagent
      (`subagent_world_city`) -> `GEO_TARGETS`, `InputRichBlockMap` +
      `InputRichBlockDetails`, `COMPOSER_BRIEFS`, `HISTORY_TAGS`.
    - `ImmichMemoryModifier` (`immich_memory`): Immich album pick + spread
      same-day selection + 64-bit `dHash` deduplication (up to 3 diverse photos) +
      Haversine stay-point route + ERA5 day weather + multimodal vision subagent
      (`subagent_immich_memory`) -> `GEO_TARGETS`, `MEDIA_ASSETS`,
      `InputRichBlockSlideshow` / `InputRichBlockPhoto`, `COMPOSER_BRIEFS`, `HISTORY_TAGS`.
    - `EarthNewsModifier` (`earth_news`): OpenAlex API (`search_papers` + `get_paper`) +
      scientific subagent (`subagent_earth_science`) with strict DOI verification ->
      `InputRichBlockDetails` (Methods / Results / Conclusions + verified DOI link),
      `COMPOSER_BRIEFS`, `HISTORY_TAGS`.
    - `ThisDayInHistoryModifier` (`this_day_in_history`): SearXNG + history subagent
      (`subagent_history`) with URL verification -> `InputRichBlockDetails`,
      `COMPOSER_BRIEFS`, `HISTORY_TAGS`.

Invariants:
    - Strictly implements `ModifierAdapter[PipelineContext]` with zero hidden flags.
    - Never publishes an unverified DOI or hallucinated external URL.
    - Zero module-level mutable state; zero `Any`, zero `object`.

Dependencies:
    asyncio, collections, dataclasses, datetime, secrets, typing, loguru,
    bot_core.application.pipeline.*, bot_core.domain.formatting,
    bot_core.infrastructure.clients.*.

Extension Point:
    Add new thematic `ModifierAdapter` plugins with their own `prompts/subagent_*.md`.
"""

from __future__ import annotations

import asyncio
import secrets
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from loguru import logger

from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    HISTORY_TAGS,
    MEDIA_ASSETS,
    RICH_SECTIONS,
    ComposerBrief,
    GeoTarget,
    HistoryTag,
    MediaAsset,
    RichSection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.photo_selection import (
    deduplicate_by_dhash_async,
    select_spread_day_candidates,
)
from bot_core.application.pipeline.rich_builder import (
    build_details_block,
    build_map_block,
    build_photo_or_slideshow_block,
)
from bot_core.application.pipeline.subagent import SubagentError, SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    EarthScienceSubagentOutput,
    HistorySubagentOutput,
    ImmichMemorySubagentOutput,
    WorldCitySubagentOutput,
    make_openalex_tools,
    make_searxng_search_tool,
)
from bot_core.domain.formatting import MONTHS_GENITIVE_RU, format_russian_date, haversine_meters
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
from bot_core.infrastructure.clients.openalex import (
    OpenAlexClient,
    OpenAlexPaper,
    normalize_doi,
)
from bot_core.infrastructure.clients.searxng import SearxngClient

_RECENT_ZONES_WINDOW: Final[int] = 2
_RECENT_COUNTRIES_WINDOW: Final[int] = 5
_RECENT_IMMICH_IDS_WINDOW: Final[int] = 30
_RECENT_DOIS_WINDOW: Final[int] = 20
_RECENT_HISTORY_WINDOW: Final[int] = 20
_STAY_POINT_RADIUS_M: Final[float] = 500.0
_MAX_ROUTE_STOPS: Final[int] = 4
_DEFAULT_GEOCODE_DELAY_SEC: Final[float] = 0.8
_WORLD_CITY_MAP_ZOOM: Final[int] = 10
_MAX_DAY_CANDIDATES: Final[int] = 8
_MAX_CAROUSEL_PHOTOS: Final[int] = 3
_DHASH_MIN_HAMMING: Final[int] = 10


@dataclass(frozen=True)
class DayRouteStop:
    """Clustered GPS stay-point stop for a single calendar day in Immich."""

    centroid_lat: float
    centroid_lon: float
    start_time: datetime | None
    end_time: datetime | None
    photo_count: int
    exif_city: str
    exif_country: str
    contains_chosen: bool


@dataclass(frozen=True)
class _ResolvedStop:
    """Geocoded day-route stop ready for chronological Russian rendering."""

    label: str
    start_time: datetime | None
    end_time: datetime | None
    photo_count: int


_MAX_FALLBACK_PLACE_LEVELS: Final[int] = 2


def _format_place_from_levels(
    *,
    levels: list[PlaceLevel],
    exif_city: str,
    exif_country: str,
) -> str:
    """Builds a Russian place label that always preserves the city and drops noisy districts."""
    if levels:
        by_kind: dict[str, str] = {}
        for level in levels:
            if level.kind not in by_kind and level.label.strip():
                by_kind[level.kind] = level.label.strip()
        city = by_kind.get("city", "")
        spot = by_kind.get("spot", "")
        area = by_kind.get("area", "")
        if city:
            parts: list[str] = []
            if spot and spot.casefold() != city.casefold():
                parts.append(spot)
            parts.append(city)
            if area and all(area.casefold() != part.casefold() for part in parts):
                parts.append(area)
            return ", ".join(parts)
        picked: list[str] = []
        for level in levels:
            label = level.label.strip()
            if label and all(label.casefold() != prev.casefold() for prev in picked):
                picked.append(label)
            if len(picked) == _MAX_FALLBACK_PLACE_LEVELS:
                break
        if picked:
            return ", ".join(picked)
    exif_parts = [part for part in (exif_city, exif_country) if part]
    return ", ".join(exif_parts)


def _wall_clock_key(item: ImmichAsset) -> tuple[bool, datetime, str]:
    """Returns a timezone-agnostic chronological sort key for same-day album assets."""
    if item.shot_at is None:
        return (True, datetime.max, item.asset_id)
    return (False, item.shot_at.replace(tzinfo=None), item.asset_id)


def _finalize_stop(
    cluster: list[tuple[ImmichAsset, float, float]],
    *,
    chosen_id: str,
) -> DayRouteStop:
    """Aggregates one GPS cluster into an immutable `DayRouteStop`."""
    count = len(cluster)
    mean_lat = sum(lat for _, lat, _ in cluster) / count
    mean_lon = sum(lon for _, _, lon in cluster) / count
    times = [asset.shot_at for asset, _, _ in cluster if asset.shot_at is not None]
    exif_city = next((asset.exif_city for asset, _, _ in cluster if asset.exif_city), "")
    exif_country = next((asset.exif_country for asset, _, _ in cluster if asset.exif_country), "")
    return DayRouteStop(
        centroid_lat=mean_lat,
        centroid_lon=mean_lon,
        start_time=times[0] if times else None,
        end_time=times[-1] if times else None,
        photo_count=count,
        exif_city=exif_city,
        exif_country=exif_country,
        contains_chosen=any(asset.asset_id == chosen_id for asset, _, _ in cluster),
    )


def _select_key_stops(stops: list[DayRouteStop]) -> list[DayRouteStop]:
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
) -> list[DayRouteStop]:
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

    stops: list[DayRouteStop] = []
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



def _build_slideshow_caption(
    selected: tuple[tuple[ImmichAsset, bytes], ...],
    place_label: str,
) -> str:
    """Builds a concise Russian date/time/place footer caption for a multi-photo slideshow."""
    parts: list[str] = []
    first_date = next((asset.shot_date for asset, _ in selected if asset.shot_date is not None), None)
    if first_date is not None:
        parts.append(first_date.strftime("%d.%m.%Y"))
    times = sorted(asset.shot_at for asset, _ in selected if asset.shot_at is not None)
    if times:
        start_s = times[0].strftime("%H:%M")
        end_s = times[-1].strftime("%H:%M")
        parts.append(start_s if start_s == end_s else f"{start_s}–{end_s}")
    if place_label:
        parts.append(place_label)
    return " · ".join(parts)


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


def _verified_footer_link(
    *,
    label: str,
    url: str,
    verified_urls: set[str],
) -> tuple[str, str] | None:
    """Returns `(label, url)` only if `url` was verbatim returned by an external tool."""
    clean_url = url.strip()
    if clean_url and clean_url in verified_urls:
        clean_label = label.strip() if label.strip() else clean_url
        return (clean_label, clean_url)
    return None


class WorldCityModifier:
    """Picks a random world settlement, researches it via subagent, and emits map + details."""

    def __init__(
        self,
        *,
        world_cities: WorldCityCatalog,
        searxng_client: SearxngClient | None = None,
    ) -> None:
        self._world_cities = world_cities
        self._searxng = searxng_client
        self._recent_zones: deque[ClimateZone] = deque(maxlen=_RECENT_ZONES_WINDOW)
        self._recent_countries: deque[str] = deque(maxlen=_RECENT_COUNTRIES_WINDOW)

    @property
    def id(self) -> str:
        return "world_city"

    @property
    def title_ru(self) -> str:
        return "Точка мира"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS, COMPOSER_BRIEFS, RICH_SECTIONS, HISTORY_TAGS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        history_zones: set[ClimateZone] = set(self._recent_zones)
        for zone_raw in ctx.history.values_for("world_city_zone", limit=_RECENT_ZONES_WINDOW):
            try:
                history_zones.add(ClimateZone(zone_raw))
            except ValueError:
                continue
        exclude_countries = ctx.history.values_for(
            "world_city_country", limit=_RECENT_COUNTRIES_WINDOW
        ) | frozenset(self._recent_countries)

        city = self._world_cities.pick_random_city(
            exclude_zones=frozenset(history_zones),
            exclude_countries=exclude_countries,
        )
        zone = classify_climate_zone(city)
        self._recent_zones.append(zone)
        self._recent_countries.append(city.country_code)

        extra_meta = (
            f"страна: {city.country_code}, "
            f"население: ~{city.population:,}, "
            f"высота: {city.elevation_m} м, "
            f"климатический пояс: {zone.value}"
        )
        verified_urls: set[str] = set()
        tools = (
            (make_searxng_search_tool(self._searxng, verified_urls=verified_urls),)
            if self._searxng is not None
            else ()
        )
        spec = SubagentSpec(
            name="world_city",
            prompt_name="subagent_world_city",
            output_schema=WorldCitySubagentOutput,
            tools=tools,
            max_steps=5,
        )
        user_prompt = (
            f"Населённый пункт: {city.name}\n"
            f"Код страны: {city.country_code}\n"
            f"Координаты: {city.lat:.4f}, {city.lon:.4f}\n"
            f"Население: ~{city.population:,}\n"
            f"Высота над уровнем моря: {city.elevation_m} м\n"
            f"Климатический пояс: {zone.value}\n"
            "Собери достоверную географическую и региональную справку и вызови `submit_result`."
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=user_prompt,
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        ctx.bus.publish(
            GEO_TARGETS,
            GeoTarget(
                label=result.russian_name,
                lat=city.lat,
                lon=city.lon,
                query_city=None,
                role="world_city",
                source_modifier=self.id,
                extra_meta=f"{result.region_ru}, {extra_meta}",
                placement_hint="[для рассказа об этом далёком месте]",
            ),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="world_city_country", value=city.country_code),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="world_city_zone", value=zone.value),
        )

        map_block = build_map_block(
            city.lat,
            city.lon,
            caption=f"{result.russian_name} · {result.region_ru}",
            zoom=_WORLD_CITY_MAP_ZOOM,
        )
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=result.details_paragraphs,
            footer_link=_verified_footer_link(
                label=result.source_label,
                url=result.source_url,
                verified_urls=verified_urls,
            ),
            is_open=False,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Карта и подробная справка: {result.russian_name} ({result.region_ru})",
                blocks=(map_block, details_block),
            ),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Далёкое место на карте: {result.russian_name} ({result.region_ru})",
                body=(
                    f"{result.russian_name} ({result.region_ru}; население ~{city.population:,}, "
                    f"высота {city.elevation_m} м). Погода этого места передана в погодной сводке.\n"
                    f"{result.brief_summary}"
                ),
                summary_label=f"география: {result.russian_name} ({city.country_code})",
                priority=40,
            ),
        )


class ImmichMemoryModifier:
    """Picks up to 3 visually distinct same-day Immich photos and analyzes them via vision subagent."""

    def __init__(
        self,
        *,
        immich_client: ImmichClient,
        album_id: str,
        reverse_geocoder: ReverseGeocoderClient | None = None,
        climate_client: ClimateAnomalyClient | None = None,
        geocode_delay_sec: float = _DEFAULT_GEOCODE_DELAY_SEC,
    ) -> None:
        self._immich = immich_client
        self._album_id = album_id.strip()
        self._reverse_geocoder = reverse_geocoder
        self._climate = climate_client
        self._geocode_delay_sec = geocode_delay_sec
        self._recent_immich_ids: deque[str] = deque(maxlen=_RECENT_IMMICH_IDS_WINDOW)

    @property
    def id(self) -> str:
        return "immich_memory"

    @property
    def title_ru(self) -> str:
        return "Фото Immich"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS, MEDIA_ASSETS, COMPOSER_BRIEFS, RICH_SECTIONS, HISTORY_TAGS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def _resolve_day_route_summary(
        self,
        *,
        stops: list[DayRouteStop],
        anchor_stop: DayRouteStop | None,
        anchor_label: str,
        same_day_total: int,
        chosen_has_gps: bool,
    ) -> str:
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

    async def _download_diverse_day_photos(
        self,
        *,
        assets: tuple[ImmichAsset, ...],
        anchor: ImmichAsset,
    ) -> tuple[tuple[ImmichAsset, bytes], ...]:
        same_day = (
            tuple(item for item in assets if item.shot_date == anchor.shot_date)
            if anchor.shot_date is not None
            else (anchor,)
        )
        candidates = select_spread_day_candidates(
            same_day,
            anchor=anchor,
            max_candidates=_MAX_DAY_CANDIDATES,
        )
        raw_results = await asyncio.gather(
            *(self._immich.download_photo(item.asset_id) for item in candidates),
            return_exceptions=True,
        )
        downloaded: list[tuple[ImmichAsset, bytes]] = []
        for item, res in zip(candidates, raw_results, strict=True):
            if isinstance(res, bytes):
                downloaded.append((item, res))
            else:
                logger.warning("Immich download failed for '{}': {}", item.asset_id, res)
        if not downloaded:
            return ()
        return await deduplicate_by_dhash_async(
            downloaded,
            max_selected=_MAX_CAROUSEL_PHOTOS,
            min_hamming=_DHASH_MIN_HAMMING,
        )

    async def run(self, ctx: PipelineContext) -> None:
        if not self._album_id:
            return
        try:
            assets = await self._immich.list_album_images(self._album_id)
        except ImmichClientError as exc:
            logger.warning("Modifier immich_memory album fetch failed: {}", exc)
            return
        if not assets:
            logger.warning("Modifier immich_memory album '{}' returned 0 images", self._album_id)
            return

        excluded = ctx.history.values_for(
            "immich_asset_id", limit=_RECENT_IMMICH_IDS_WINDOW
        ) | frozenset(self._recent_immich_ids)
        pool = [item for item in assets if item.asset_id not in excluded]
        candidates = pool if pool else list(assets)
        chosen = candidates[secrets.randbelow(len(candidates))]

        chosen_has_gps = chosen.lat is not None and chosen.lon is not None
        day_stops = cluster_day_stay_points(assets, chosen=chosen)
        anchor_stop: DayRouteStop | None = None
        anchor_lat = chosen.lat
        anchor_lon = chosen.lon
        if not chosen_has_gps and day_stops:
            anchor_stop = max(day_stops, key=lambda item: item.photo_count)
            anchor_lat = anchor_stop.centroid_lat
            anchor_lon = anchor_stop.centroid_lon

        photos_task = self._download_diverse_day_photos(assets=assets, anchor=chosen)
        geo_task = (
            self._reverse_geocoder.reverse_levels(lat=anchor_lat, lon=anchor_lon)
            if self._reverse_geocoder is not None
            and anchor_lat is not None
            and anchor_lon is not None
            else asyncio.sleep(0, result=[])
        )
        hist_task = (
            self._climate.fetch_day_weather(
                lat=anchor_lat,
                lon=anchor_lon,
                target_date=chosen.shot_date,
                today=ctx.local_today,
            )
            if self._climate is not None
            and anchor_lat is not None
            and anchor_lon is not None
            and chosen.shot_date is not None
            else asyncio.sleep(0, result=None)
        )
        photos_res, geo_res, hist_res = await asyncio.gather(
            photos_task,
            geo_task,
            hist_task,
            return_exceptions=True,
        )
        if not isinstance(photos_res, tuple) or not photos_res:
            logger.warning(
                "Modifier immich_memory failed to fetch photos for '{}': {}",
                chosen.asset_id,
                photos_res,
            )
            return

        levels: list[PlaceLevel] = geo_res if isinstance(geo_res, list) else []
        exif_city = (
            chosen.exif_city
            if chosen.exif_city
            else (anchor_stop.exif_city if anchor_stop is not None else "")
        )
        exif_country = (
            chosen.exif_country
            if chosen.exif_country
            else (anchor_stop.exif_country if anchor_stop is not None else "")
        )
        place_label = _format_place_from_levels(
            levels=levels,
            exif_city=exif_city,
            exif_country=exif_country,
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
        hist_weather = hist_res if isinstance(hist_res, HistoricalDayWeather) else None

        vision = await self._run_vision_subagent(
            ctx=ctx,
            selected=photos_res,
            place_label=place_label,
            day_route=day_route,
            hist_weather=hist_weather,
        )
        for asset, _ in photos_res:
            self._recent_immich_ids.append(asset.asset_id)

        self._publish_artifacts(
            ctx=ctx,
            selected=photos_res,
            vision=vision,
            place_label=place_label,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            hist_weather=hist_weather,
            day_route=day_route,
        )

    async def _run_vision_subagent(
        self,
        *,
        ctx: PipelineContext,
        selected: tuple[tuple[ImmichAsset, bytes], ...],
        place_label: str,
        day_route: str,
        hist_weather: HistoricalDayWeather | None,
    ) -> ImmichMemorySubagentOutput:
        lines: list[str] = [f"Передано фотографий: {len(selected)}"]
        first_asset = selected[0][0]
        if first_asset.shot_date is not None:
            lines.append(f"Дата съёмки: {format_russian_date(first_asset.shot_date)}")
        if place_label:
            lines.append(f"Место: {place_label}")
        if day_route:
            lines.append(f"Маршрут дня: {day_route}")
        if hist_weather is not None:
            lines.append(f"Погода в день съёмки: {hist_weather.to_russian_summary()}")
        for idx, (asset, _) in enumerate(selected, start=1):
            t_str = asset.shot_at.strftime("%H:%M") if asset.shot_at is not None else "время неизвестно"
            desc = f" · подпись: {asset.description}" if asset.description else ""
            lines.append(f"Кадр {idx}: {t_str}{desc}")
        lines.append("Проанализируй кадры честно и вызови `submit_result`.")

        spec = SubagentSpec(
            name="immich_memory",
            prompt_name="subagent_immich_memory",
            output_schema=ImmichMemorySubagentOutput,
            tools=(),
            max_steps=3,
        )
        return await ctx.subagent.run(
            spec,
            user_prompt="\n".join(lines),
            images=tuple(raw for _, raw in selected),
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

    def _publish_artifacts(
        self,
        *,
        ctx: PipelineContext,
        selected: tuple[tuple[ImmichAsset, bytes], ...],
        vision: ImmichMemorySubagentOutput,
        place_label: str,
        anchor_lat: float | None,
        anchor_lon: float | None,
        hist_weather: HistoricalDayWeather | None,
        day_route: str,
    ) -> None:
        media_assets: list[MediaAsset] = []
        for idx, (asset, raw_bytes) in enumerate(selected):
            prefix_parts: list[str] = []
            if asset.shot_date is not None:
                prefix_parts.append(asset.shot_date.strftime("%d.%m.%Y"))
            if asset.shot_at is not None:
                prefix_parts.append(asset.shot_at.strftime("%H:%M"))
            if place_label:
                prefix_parts.append(place_label)
            sub_cap = vision.photo_captions[idx].strip() if idx < len(vision.photo_captions) else ""
            prefix = " · ".join(prefix_parts)
            caption = f"{prefix} — {sub_cap}" if prefix and sub_cap else (sub_cap if sub_cap else prefix)

            media_item = MediaAsset(
                asset_id=asset.asset_id,
                image_bytes=raw_bytes,
                filename=f"memory_{idx + 1}_{asset.asset_id[:8]}.jpg",
                caption=caption,
                source_modifier=self.id,
                shot_at=asset.shot_at,
            )
            media_assets.append(media_item)
            ctx.bus.publish(MEDIA_ASSETS, media_item)
            ctx.bus.publish(
                HISTORY_TAGS,
                HistoryTag(modifier_id=self.id, key="immich_asset_id", value=asset.asset_id),
            )

        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Фото из общего альбома ({len(media_assets)} шт., {place_label if place_label else 'Immich'})",
                blocks=(
                    build_photo_or_slideshow_block(
                        media_assets,
                        slideshow_caption=_build_slideshow_caption(selected, place_label),
                    ),
                ),
            ),
        )
        if anchor_lat is not None and anchor_lon is not None and place_label:
            ctx.bus.publish(
                GEO_TARGETS,
                GeoTarget(
                    label=place_label,
                    lat=anchor_lat,
                    lon=anchor_lon,
                    query_city=None,
                    role="immich_memory",
                    source_modifier=self.id,
                    extra_meta="место съёмки фотовоспоминания",
                    placement_hint="[для воспоминания по фото — сравни с погодой в день съёмки]",
                    dedup_near_existing=True,
                ),
            )

        first_asset = selected[0][0]
        meta_lines: list[str] = []
        if first_asset.shot_date is not None:
            meta_lines.append(f"Дата съёмки: {format_russian_date(first_asset.shot_date)}")
        if place_label:
            meta_lines.append(f"Место: {place_label}")
        if day_route:
            meta_lines.append(day_route)
        if hist_weather is not None:
            meta_lines.append(f"Погода в день съёмки: {hist_weather.to_russian_summary()}")
        meta_lines.append(f"Описание кадров ({len(media_assets)} фото): {vision.day_narrative_brief}")
        if vision.notable_details:
            meta_lines.append("Детали: " + "; ".join(vision.notable_details))

        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Общее фотовоспоминание (кадры встроены в сообщение)",
                body="\n".join(meta_lines),
                summary_label=f"фото Immich ({len(media_assets)} шт., {place_label if place_label else 'альбом'})",
                priority=30,
            ),
        )


class EarthNewsModifier:
    """Researches one peer-reviewed Earth-science paper via OpenAlex subagent with DOI verification."""

    def __init__(self, *, openalex_client: OpenAlexClient) -> None:
        self._openalex = openalex_client
        self._recent_dois: deque[str] = deque(maxlen=_RECENT_DOIS_WINDOW)

    @property
    def id(self) -> str:
        return "earth_news"

    @property
    def title_ru(self) -> str:
        return "Наука о Земле"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS, RICH_SECTIONS, HISTORY_TAGS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        excluded_dois = ctx.history.values_for(
            "earth_science_doi", limit=_RECENT_DOIS_WINDOW
        ) | frozenset(self._recent_dois)
        seen_papers: dict[str, OpenAlexPaper] = {}
        search_tool, get_tool = make_openalex_tools(
            self._openalex,
            reference_today=ctx.local_today,
            excluded_dois=excluded_dois,
            seen_papers=seen_papers,
        )
        spec = SubagentSpec(
            name="earth_science",
            prompt_name="subagent_earth_science",
            output_schema=EarthScienceSubagentOutput,
            tools=(search_tool, get_tool),
            max_steps=6,
        )
        month_ru = MONTHS_GENITIVE_RU[ctx.local_today.month - 1]
        excluded_line = (
            "Недавно использованные DOI (исключить): " + ", ".join(sorted(excluded_dois)[:10])
            if excluded_dois
            else "Список исключений пуст."
        )
        user_prompt = (
            f"Текущая дата: {ctx.local_today.day} {month_ru} {ctx.local_today.year}.\n"
            f"{excluded_line}\n"
            "Найди одну сильную рецензируемую научную статью через OpenAlex и вызови `submit_result`."
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=user_prompt,
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        norm_doi = normalize_doi(result.paper_doi)
        verified_paper = seen_papers.get(norm_doi.casefold())
        if verified_paper is None:
            msg = f"earth_science subagent submitted unverified DOI '{result.paper_doi}'"
            raise SubagentError(msg)

        self._recent_dois.append(verified_paper.doi)
        journal_label = verified_paper.journal if verified_paper.journal else result.journal
        footer_label = (
            f"{journal_label} · DOI: {verified_paper.doi}"
            if journal_label
            else f"DOI: {verified_paper.doi}"
        )
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=(
                f"<b>Методы:</b> {result.methods_paragraph}",
                f"<b>Результаты:</b> {result.results_paragraph}",
                f"<b>Выводы:</b> {result.conclusions_paragraph}",
            ),
            footer_link=(footer_label, verified_paper.doi_url),
            is_open=False,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Научная статья: {result.title_ru}",
                blocks=(details_block,),
            ),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="earth_science_doi", value=verified_paper.doi),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Свежее научное исследование: {result.title_ru}",
                body=(
                    f"Журнал: {journal_label} ({result.publication_date}).\n"
                    f"{result.brief_summary}\n"
                    "Подробные методы, цифры и ссылка на оригинал раскроются в сворачиваемом блоке."
                ),
                summary_label=f"наука о Земле (DOI {verified_paper.doi})",
                priority=50,
            ),
        )


class ThisDayInHistoryModifier:
    """Researches one verified calendar-day historical event via subagent and emits details."""

    def __init__(self, *, searxng_client: SearxngClient | None = None) -> None:
        self._searxng = searxng_client
        self._recent_keys: deque[str] = deque(maxlen=_RECENT_HISTORY_WINDOW)

    @property
    def id(self) -> str:
        return "this_day_in_history"

    @property
    def title_ru(self) -> str:
        return "День в истории"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS, RICH_SECTIONS, HISTORY_TAGS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        month_ru = MONTHS_GENITIVE_RU[ctx.local_today.month - 1]
        day_label = f"{ctx.local_today.day} {month_ru}"
        excluded = ctx.history.values_for(
            "history_event_key", limit=_RECENT_HISTORY_WINDOW
        ) | frozenset(self._recent_keys)

        verified_urls: set[str] = set()
        tools = (
            (make_searxng_search_tool(self._searxng, verified_urls=verified_urls),)
            if self._searxng is not None
            else ()
        )
        spec = SubagentSpec(
            name="history",
            prompt_name="subagent_history",
            output_schema=HistorySubagentOutput,
            tools=tools,
            max_steps=5,
        )
        excluded_line = (
            "Исключить уже показанные события: " + ", ".join(sorted(excluded)[:10])
            if excluded
            else "Список исключений пуст."
        )
        user_prompt = (
            f"Календарная дата: строго {day_label}.\n"
            f"{excluded_line}\n"
            "Найди одно достоверное событие строго на эту дату и вызови `submit_result`."
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=user_prompt,
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        event_key = result.event_key.strip().lower()
        self._recent_keys.append(event_key)
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=result.details_paragraphs,
            footer_link=_verified_footer_link(
                label=result.source_label,
                url=result.source_url,
                verified_urls=verified_urls,
            ),
            is_open=False,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Историческая справка ({result.year}): {result.event_title_ru}",
                blocks=(details_block,),
            ),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="history_event_key", value=event_key),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Историческая дата ({day_label}, {result.year}): {result.event_title_ru}",
                body=result.brief_summary,
                summary_label=f"день в истории: {day_label} ({result.year})",
                priority=60,
            ),
        )
