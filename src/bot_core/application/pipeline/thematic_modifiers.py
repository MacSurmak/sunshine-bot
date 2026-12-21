"""Thematic DAG modifiers: world city, Immich photo memory, Earth science, and history.

Responsibility:
    Implements the 4 thematic `ModifierAdapter` plugins on top of `ArtifactBus`:
    - `WorldCityModifier` (`world_city`): GeoNames settlement pick + `GEO_TARGETS` +
      interactive `InputRichBlockMap` in `RICH_SECTIONS` + anti-repeat `HISTORY_TAGS`.
    - `ImmichMemoryModifier` (`immich_memory`): Immich album pick + Haversine
      stay-point day route + Nominatim + ERA5 historical day weather + `GEO_TARGETS` +
      `MEDIA_ASSETS` + inline `InputRichBlockPhoto` in `RICH_SECTIONS` + `HISTORY_TAGS`.
    - `EarthNewsModifier` (`earth_news`): Earth science brief for the current date.
    - `ThisDayInHistoryModifier` (`this_day_in_history`): calendar-day history brief.

Invariants:
    - Strictly implements `ModifierAdapter[PipelineContext]` with zero hidden flags.
    - Zero module-level mutable state; in-memory cooldown deques live on instances.
    - Zero `Any`, zero `object`.

Dependencies:
    asyncio, collections, dataclasses, datetime, secrets, typing, loguru,
    bot_core.application.pipeline.*, bot_core.domain.formatting,
    bot_core.infrastructure.clients.*.

Extension Point:
    Plug dedicated `SubagentSpec` calls inside each modifier's `run(ctx)` method
    without altering `ArtifactBus` or `DigestService`.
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
from bot_core.application.pipeline.rich_builder import (
    build_map_block,
    build_photo_or_slideshow_block,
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

_RECENT_ZONES_WINDOW: Final[int] = 2
_RECENT_COUNTRIES_WINDOW: Final[int] = 5
_RECENT_IMMICH_IDS_WINDOW: Final[int] = 30
_STAY_POINT_RADIUS_M: Final[float] = 500.0
_MAX_ROUTE_STOPS: Final[int] = 4
_DEFAULT_GEOCODE_DELAY_SEC: Final[float] = 0.8
_WORLD_CITY_MAP_ZOOM: Final[int] = 10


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


class WorldCityModifier:
    """Picks a random world settlement, emits a GeoTarget, interactive map, and brief."""

    def __init__(self, *, world_cities: WorldCityCatalog) -> None:
        self._world_cities = world_cities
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
        exclude_countries = ctx.history.values_for("world_city_country", limit=_RECENT_COUNTRIES_WINDOW) | frozenset(self._recent_countries)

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
        ctx.bus.publish(
            GEO_TARGETS,
            GeoTarget(
                label=city.name,
                lat=city.lat,
                lon=city.lon,
                query_city=None,
                role="world_city",
                source_modifier=self.id,
                extra_meta=extra_meta,
                placement_hint="[для блока «Точка мира»]",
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
            caption=f"{city.name} ({city.country_code})",
            zoom=_WORLD_CITY_MAP_ZOOM,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Интерактивная карта точки мира: {city.name} ({city.country_code})",
                blocks=(map_block,),
            ),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Точка мира",
                body=(
                    f"{city.name} ({extra_meta}) — полная погода и показатели среды переданы "
                    "в блоке погоды. Сделай прицельный запрос через `search_web` "
                    "(название населённого пункта + страна/регион) по энциклопедическим, "
                    "географическим или официальным региональным источникам и найди живую "
                    "достоверную особенность именно этого места (отсеивая одноимённые города)."
                ),
                summary_label=f"город мира: {city.name} ({city.country_code})",
                priority=40,
            ),
        )


class ImmichMemoryModifier:
    """Picks an unseen Immich photo memory, clusters same-day route, and emits inline media."""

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

        excluded = ctx.history.values_for("immich_asset_id", limit=_RECENT_IMMICH_IDS_WINDOW) | frozenset(self._recent_immich_ids)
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
                today=ctx.local_today,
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
            logger.warning("Modifier immich_memory photo failed for '{}': {}", chosen.asset_id, preview_res)
            return

        if isinstance(geo_res, BaseException):
            logger.warning("Immich reverse geocoding failed for '{}': {}", chosen.asset_id, geo_res)
        if isinstance(hist_res, BaseException):
            logger.warning("Immich historical weather failed for '{}': {}", chosen.asset_id, hist_res)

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

        self._publish_artifacts(
            ctx=ctx,
            chosen=chosen,
            image_bytes=preview_res,
            place_label=place_label,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            hist_weather=hist_res if isinstance(hist_res, HistoricalDayWeather) else None,
            day_route=day_route,
        )

    def _publish_artifacts(
        self,
        *,
        ctx: PipelineContext,
        chosen: ImmichAsset,
        image_bytes: bytes,
        place_label: str,
        anchor_lat: float | None,
        anchor_lon: float | None,
        hist_weather: HistoricalDayWeather | None,
        day_route: str,
    ) -> None:
        facts: list[str] = [
            "К этому дайджесту встроено общее фото из альбома Immich "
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

        caption = " · ".join(caption_parts)
        media_asset = MediaAsset(
            asset_id=chosen.asset_id,
            image_bytes=image_bytes,
            filename=f"memory_{chosen.asset_id[:8]}.jpg",
            caption=caption,
            source_modifier=self.id,
            shot_at=chosen.shot_at,
        )
        ctx.bus.publish(MEDIA_ASSETS, media_asset)
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="immich_asset_id", value=chosen.asset_id),
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Фотовоспоминание из альбома ({place_label if place_label else 'Immich'})",
                blocks=(build_photo_or_slideshow_block((media_asset,)),),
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
                    placement_hint="[для блока «Фотовоспоминание» — сравни с погодой в день съёмки]",
                    dedup_near_existing=True,
                ),
            )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Фотовоспоминание (снимок встроен в дайджест)",
                body="; ".join(facts),
                summary_label=f"фото Immich ({place_label if place_label else 'альбом Immich'})",
                priority=30,
            ),
        )


class EarthNewsModifier:
    """Publishes an Earth-science research assignment for the current date."""

    @property
    def id(self) -> str:
        return "earth_news"

    @property
    def title_ru(self) -> str:
        return "Наука о Земле"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS,)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        month_ru = MONTHS_GENITIVE_RU[ctx.local_today.month - 1]
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Наука о Земле",
                body=(
                    f"Найди самостоятельно через `search_web` свежую достоверную научную новость "
                    f"(актуальную на {month_ru} {ctx.local_today.year}) из области наук о Земле, "
                    "географии, картографии, климата, океанов, геологии или спутниковых наблюдений. "
                    "Правило источников: опирайся на научные журналы, научные редакции, институты, "
                    "университеты и профильные космические/геофизические агентства; игнорируй блоги "
                    "и кликбейт без проверяемых цифр и дат."
                ),
                summary_label="наука о Земле (поиск LLM)",
                priority=50,
            ),
        )


class ThisDayInHistoryModifier:
    """Publishes a calendar-day historical event assignment."""

    @property
    def id(self) -> str:
        return "this_day_in_history"

    @property
    def title_ru(self) -> str:
        return "День в истории"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS,)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        month_ru = MONTHS_GENITIVE_RU[ctx.local_today.month - 1]
        day_label = f"{ctx.local_today.day} {month_ru}"
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Этот день в истории",
                body=(
                    f"Найди самостоятельно через `search_web` достоверные исторические события, "
                    f"произошедшие строго {day_label}, по энциклопедическим и историческим хроникам. "
                    "Выбери одно светлое или любопытное событие (наука, география, открытия, культура) "
                    "с точно подтверждённым годом и фактами из сниппетов."
                ),
                summary_label=f"день в истории: {day_label} (поиск LLM)",
                priority=60,
            ),
        )
