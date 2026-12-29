"""World city geography DAG modifier (`world_city`).

Responsibility:
    Picks a least-used world city via spherical H3 `res=2` hexagons and runs
    the isolated `subagent_world_city` research agent to publish map, details,
    geo target, composer brief, and history tags.

Invariants:
    - Strictly stateless; history anti-repeat comes from `ctx.history`.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    typing, bot_core.application.pipeline.*, bot_core.infrastructure.clients.*.

Extension Point:
    Add additional world-city enrichment tools or map styling here.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    HISTORY_TAGS,
    RICH_SECTIONS,
    ComposerBrief,
    GeoTarget,
    HistoryTag,
    RichSection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.modifiers.earth_news import verified_footer_link
from bot_core.application.pipeline.rich_builder import build_details_block, build_map_block
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    WorldCitySubagentOutput,
    make_searxng_search_tool,
)
from bot_core.infrastructure.clients.geo import WorldCityCatalog, city_h3_cell
from bot_core.infrastructure.clients.searxng import SearxngClient

_WORLD_CITY_MAP_ZOOM: Final[int] = 10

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

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        city = self._world_cities.pick_random_city(
            hex_counts=ctx.history.counts_for("world_city_hex"),
            country_counts=ctx.history.counts_for("world_city_country"),
            city_counts=ctx.history.counts_for("world_city_id"),
        )
        hex_cell = city_h3_cell(
            city.lat,
            city.lon,
            resolution=self._world_cities.h3_resolution,
        )

        extra_meta = (
            f"страна: {city.country_code}, "
            f"население: ~{city.population:,}, "
            f"высота: {city.elevation_m} м"
        )
        verified_urls: set[str] = set()
        tools = (
            (make_searxng_search_tool(self._searxng, verified_urls=verified_urls, max_calls=8),)
            if self._searxng is not None
            else ()
        )
        spec = SubagentSpec(
            name="world_city",
            prompt_name="subagent_world_city",
            output_schema=WorldCitySubagentOutput,
            tools=tools,
            max_steps=12,
        )
        user_prompt = (
            f"Населённый пункт: {city.name}\n"
            f"Код страны: {city.country_code}\n"
            f"Координаты: {city.lat:.4f}, {city.lon:.4f}\n"
            f"Население: ~{city.population:,}\n"
            f"Высота над уровнем моря: {city.elevation_m} м\n"
            "Собери достоверную и живую справку о стране, территории, самом населённом пункте, "
            "его истории, культуре, традициях и жизни людей (природу и климат дай кратко как фон) "
            "и вызови `submit_result`."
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
            HistoryTag(modifier_id=self.id, key="world_city_hex", value=hex_cell),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="world_city_country", value=city.country_code),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="world_city_id", value=str(city.geoname_id)),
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
            footer_link=verified_footer_link(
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
