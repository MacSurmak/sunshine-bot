"""Immich shared-album photo memory DAG modifier (`immich_memory`).

Responsibility:
    Selects an unrepeated memory day from Immich, deduplicates photos via 64-bit
    `dHash`, resolves stay-point routes via Nominatim and ERA5 historical day
    weather, runs the multimodal `subagent_immich_memory` vision subagent, and
    publishes rich slideshow/photo blocks and composer briefs.

Invariants:
    - Strictly stateless; anti-repeat comes from `ctx.history`.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    asyncio, types, typing, loguru, bot_core.application.pipeline.*,
    bot_core.domain.formatting, bot_core.infrastructure.clients.*.

Extension Point:
    Add film-scan filtering or multi-album memory policies here.
"""

from __future__ import annotations

import asyncio
from types import MappingProxyType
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
from bot_core.application.pipeline.modifiers.immich_route import (
    DayRouteStop,
    ResolvedStop,
    build_slideshow_caption,
    cluster_day_stay_points,
    format_place_from_levels,
    format_resolved_stop,
    merge_adjacent_resolved_stops,
    pick_random_day_group,
)
from bot_core.application.pipeline.photo_selection import (
    deduplicate_by_dhash_async,
    select_spread_day_candidates,
)
from bot_core.application.pipeline.rich_builder import build_photo_or_slideshow_block
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import ImmichMemorySubagentOutput
from bot_core.domain.formatting import format_russian_date
from bot_core.infrastructure.clients.immich import ImmichAsset, ImmichClient, ImmichClientError
from bot_core.infrastructure.clients.modifiers import ClimateAnomalyClient, HistoricalDayWeather
from bot_core.infrastructure.clients.nominatim import ReverseGeocoderClient

_RECENT_IMMICH_DAYS_WINDOW: Final[int] = 20
_DEFAULT_GEOCODE_DELAY_SEC: Final[float] = 0.8
_MAX_DAY_CANDIDATES: Final[int] = 12
_MAX_CAROUSEL_PHOTOS: Final[int] = 5
_DHASH_MIN_HAMMING: Final[int] = 10
_SCENE_TYPE_GUIDANCE: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "couple_or_shared": "совместный момент пары",
        "solo_portrait": (
            "сольный портрет или селфи (пиши именно об этом кадре и её образе/моменте, "
            "не выдумывай совместный вечер или прогулку вдвоём)"
        ),
        "place_without_people": (
            "пейзаж или место без людей в кадре (опирайся на атмосферу места и маршрута, "
            "не выдумывай отсутствующих людей)"
        ),
        "mixed": "разнородные кадры дня (ориентируйся строго на описание конкретных кадров)",
    }
)

def _pick_representative_coords(
    day_stops: list[DayRouteStop],
    day_assets: tuple[ImmichAsset, ...],
) -> tuple[float | None, float | None]:
    """Selects primary GPS coordinates from the largest stay-point or first geotagged frame."""
    if day_stops:
        main_stop = max(day_stops, key=lambda item: item.photo_count)
        return main_stop.centroid_lat, main_stop.centroid_lon
    first_gps = next(
        (item for item in day_assets if item.lat is not None and item.lon is not None),
        None,
    )
    if first_gps is not None:
        return first_gps.lat, first_gps.lon
    return None, None


def _extract_exif_fallback_place(day_assets: tuple[ImmichAsset, ...]) -> str:
    """Builds a fallback place label from EXIF city and country fields."""
    exif_city = next((item.exif_city for item in day_assets if item.exif_city), "")
    exif_country = next((item.exif_country for item in day_assets if item.exif_country), "")
    return ", ".join(part for part in (exif_city, exif_country) if part)


def _format_photo_caption(asset: ImmichAsset, place_title: str, sub_caption: str) -> str:
    """Formats a single photo caption with date, time, place, and vision caption."""
    prefix_parts: list[str] = []
    if asset.shot_date is not None:
        prefix_parts.append(asset.shot_date.strftime("%d.%m.%Y"))
    if asset.shot_at is not None:
        prefix_parts.append(asset.shot_at.strftime("%H:%M"))
    if place_title:
        prefix_parts.append(place_title)
    prefix = " · ".join(prefix_parts)
    if prefix and sub_caption:
        return f"{prefix} — {sub_caption}"
    return sub_caption if sub_caption else prefix


def _build_memory_brief_lines(
    *,
    first_asset: ImmichAsset,
    place_title: str,
    day_route: str,
    hist_weather: HistoricalDayWeather | None,
    vision: ImmichMemorySubagentOutput,
    photo_count: int,
) -> list[str]:
    """Assembles the Russian metadata lines for the composer brief."""
    meta_lines: list[str] = []
    if first_asset.shot_date is not None:
        meta_lines.append(f"Дата съёмки: {format_russian_date(first_asset.shot_date)}")
    if place_title:
        meta_lines.append(f"Место: {place_title}")
    if day_route:
        meta_lines.append(day_route)
    if hist_weather is not None:
        meta_lines.append(f"Погода в день съёмки: {hist_weather.to_russian_summary()}")
    scene_note = _SCENE_TYPE_GUIDANCE.get(vision.scene_type, _SCENE_TYPE_GUIDANCE["mixed"])
    meta_lines.append(f"Тип сцены на фото: {scene_note}")
    meta_lines.append(f"Описание дня и кадров ({photo_count} фото): {vision.day_narrative_brief}")
    if vision.notable_details:
        meta_lines.append("Детали: " + "; ".join(vision.notable_details))
    return meta_lines


class ImmichMemoryModifier:
    """Picks one random day uniformly, maps its full route, and sends 1..5 chronological photos."""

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

    @property
    def auto_provide(self) -> bool:
        return False

    async def _resolve_day_route(
        self,
        *,
        stops: list[DayRouteStop],
        same_day_total: int,
    ) -> tuple[str, str]:
        """Geocodes every stop of the day in chronological order, returning `(route_text, fallback_place)`."""
        if not stops:
            return "", ""
        resolved: list[ResolvedStop] = []
        for idx, stop in enumerate(stops):
            if self._reverse_geocoder is not None:
                if idx > 0 and self._geocode_delay_sec > 0.0:
                    await asyncio.sleep(self._geocode_delay_sec)
                levels = await self._reverse_geocoder.reverse_levels(
                    lat=stop.centroid_lat,
                    lon=stop.centroid_lon,
                )
                label = format_place_from_levels(
                    levels=levels,
                    exif_city=stop.exif_city,
                    exif_country=stop.exif_country,
                )
            else:
                label = format_place_from_levels(
                    levels=[],
                    exif_city=stop.exif_city,
                    exif_country=stop.exif_country,
                )
            if label:
                resolved.append(
                    ResolvedStop(
                        label=label,
                        start_time=stop.start_time,
                        end_time=stop.end_time,
                        photo_count=stop.photo_count,
                    )
                )

        merged = merge_adjacent_resolved_stops(resolved)
        if not merged:
            return "", ""
        primary_stop = max(merged, key=lambda item: item.photo_count)
        parts = [format_resolved_stop(stop) for stop in merged]
        route_text = f"маршрут дня ({same_day_total} фото): " + " → ".join(parts)
        return route_text, primary_stop.label

    async def _download_diverse_day_photos(
        self,
        day_assets: tuple[ImmichAsset, ...],
    ) -> tuple[tuple[ImmichAsset, bytes], ...]:
        candidates = select_spread_day_candidates(
            day_assets,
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

        excluded_days = ctx.history.values_for(
            "immich_day_date", limit=_RECENT_IMMICH_DAYS_WINDOW
        )
        day_key, day_assets = pick_random_day_group(assets, excluded_days=excluded_days)
        if not day_assets:
            return

        day_stops = cluster_day_stay_points(day_assets)
        rep_lat, rep_lon = _pick_representative_coords(day_stops, day_assets)

        shot_date = day_assets[0].shot_date
        photos_task = self._download_diverse_day_photos(day_assets)
        route_task = self._resolve_day_route(stops=day_stops, same_day_total=len(day_assets))
        hist_task = (
            self._climate.fetch_day_weather(
                lat=rep_lat,
                lon=rep_lon,
                target_date=shot_date,
                today=ctx.local_today,
            )
            if self._climate is not None
            and rep_lat is not None
            and rep_lon is not None
            and shot_date is not None
            else asyncio.sleep(0, result=None)
        )
        photos_res, route_res, hist_res = await asyncio.gather(
            photos_task,
            route_task,
            hist_task,
            return_exceptions=True,
        )
        if not isinstance(photos_res, tuple) or not photos_res:
            logger.warning(
                "Modifier immich_memory failed to fetch photos for day '{}': {}",
                day_key,
                photos_res,
            )
            return

        day_route, fallback_place = route_res if isinstance(route_res, tuple) else ("", "")
        if not fallback_place:
            fallback_place = _extract_exif_fallback_place(day_assets)
        hist_weather = hist_res if isinstance(hist_res, HistoricalDayWeather) else None

        vision = await self._run_vision_subagent(
            ctx=ctx,
            selected=photos_res,
            day_route=day_route,
            fallback_place=fallback_place,
            hist_weather=hist_weather,
        )

        place_title = vision.place_title.strip() or fallback_place
        self._publish_artifacts(
            ctx=ctx,
            day_key=day_key,
            selected=photos_res,
            vision=vision,
            place_title=place_title,
            rep_lat=rep_lat,
            rep_lon=rep_lon,
            hist_weather=hist_weather,
            day_route=day_route,
        )

    async def _run_vision_subagent(
        self,
        *,
        ctx: PipelineContext,
        selected: tuple[tuple[ImmichAsset, bytes], ...],
        day_route: str,
        fallback_place: str,
        hist_weather: HistoricalDayWeather | None,
    ) -> ImmichMemorySubagentOutput:
        lines: list[str] = [f"Передано фотографий (в хронологическом порядке): {len(selected)}"]
        first_asset = selected[0][0]
        if first_asset.shot_date is not None:
            lines.append(f"Дата съёмки: {format_russian_date(first_asset.shot_date)}")
        if day_route:
            lines.append(f"Полный маршрут дня: {day_route}")
        elif fallback_place:
            lines.append(f"Адрес по EXIF: {fallback_place}")
        if hist_weather is not None:
            lines.append(f"Архивная погода в день съёмки: {hist_weather.to_russian_summary()}")
        labeled_images: list[tuple[str, bytes]] = []
        for idx, (asset, raw_bytes) in enumerate(selected, start=1):
            t_str = asset.shot_at.strftime("%H:%M") if asset.shot_at is not None else "время неизвестно"
            desc = f" · подпись: {asset.description}" if asset.description else ""
            labeled_images.append((f"Кадр {idx} ({t_str}{desc}):", raw_bytes))
        lines.append(
            "Ниже каждый снимок подписан своим номером `Кадр N`. "
            "Проанализируй весь маршрут дня и каждый кадр отдельно и вызови `submit_result`."
        )

        expected_indices = set(range(1, len(selected) + 1))

        def _validate_captions(out: ImmichMemorySubagentOutput) -> str | None:
            got_indices = [item.photo_index for item in out.photo_captions]
            if len(got_indices) != len(expected_indices) or set(got_indices) != expected_indices:
                return (
                    f"photo_captions must contain every photo_index 1..{len(selected)} "
                    f"exactly once; got {got_indices}."
                )
            return None

        spec = SubagentSpec(
            name="immich_memory",
            prompt_name="subagent_immich_memory",
            output_schema=ImmichMemorySubagentOutput,
            tools=(),
            max_steps=3,
            post_validate=_validate_captions,
        )
        return await ctx.subagent.run(
            spec,
            user_prompt="\n".join(lines),
            labeled_images=tuple(labeled_images),
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

    def _publish_artifacts(
        self,
        *,
        ctx: PipelineContext,
        day_key: str | None,
        selected: tuple[tuple[ImmichAsset, bytes], ...],
        vision: ImmichMemorySubagentOutput,
        place_title: str,
        rep_lat: float | None,
        rep_lon: float | None,
        hist_weather: HistoricalDayWeather | None,
        day_route: str,
    ) -> None:
        caption_by_index = {pc.photo_index: pc.caption.strip() for pc in vision.photo_captions}
        media_assets: list[MediaAsset] = []
        for idx, (asset, raw_bytes) in enumerate(selected):
            media_item = MediaAsset(
                asset_id=asset.asset_id,
                image_bytes=raw_bytes,
                filename=f"memory_{idx + 1}_{asset.asset_id[:8]}.jpg",
                caption=_format_photo_caption(asset, place_title, caption_by_index.get(idx + 1, "")),
                source_modifier=self.id,
                shot_at=asset.shot_at,
            )
            media_assets.append(media_item)
            ctx.bus.publish(MEDIA_ASSETS, media_item)

        if day_key is not None:
            ctx.bus.publish(
                HISTORY_TAGS,
                HistoryTag(modifier_id=self.id, key="immich_day_date", value=day_key),
            )

        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Фото из общего альбома ({len(media_assets)} шт., {place_title if place_title else 'Immich'})",
                blocks=(
                    build_photo_or_slideshow_block(
                        media_assets,
                        slideshow_caption=build_slideshow_caption(selected, place_title),
                    ),
                ),
            ),
        )
        if rep_lat is not None and rep_lon is not None and place_title:
            ctx.bus.publish(
                GEO_TARGETS,
                GeoTarget(
                    label=place_title,
                    lat=rep_lat,
                    lon=rep_lon,
                    query_city=None,
                    role="immich_memory",
                    source_modifier=self.id,
                    extra_meta="место съёмки фотовоспоминания",
                    placement_hint="[для воспоминания по фото — сравни с погодой в день съёмки]",
                    dedup_near_existing=True,
                ),
            )

        meta_lines = _build_memory_brief_lines(
            first_asset=selected[0][0],
            place_title=place_title,
            day_route=day_route,
            hist_weather=hist_weather,
            vision=vision,
            photo_count=len(media_assets),
        )

        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Общее фотовоспоминание (кадры встроены в сообщение)",
                body="\n".join(meta_lines),
                summary_label=f"фото Immich ({len(media_assets)} шт., {place_title if place_title else 'альбом'})",
                priority=30,
            ),
        )
