"""Global museum & folk-craft showcase DAG modifier (`museum_object`).

Responsibility:
    Discovers a genuinely random museum object, decorative-art piece, or folk
    craft from anywhere in the world (with balanced Russian/Russian North and
    worldwide coverage) via `MuseumClient`'s Wikimedia Commons Category Random
    Walk, downloads 1..4 full-frame photographs without artificial cropping,
    runs the multimodal + web-research `subagent_museum_object` (with
    `labeled_images` for VLM visual quality filtering/captioning and SearXNG
    `search_web` for deep historical context), and publishes a captioned
    photo/carousel + collapsible details card with a verified source link.

Invariants:
    - Random selection is 100% programmatic (`secrets.randbelow` over live
      Wikimedia Commons categories), never delegated to LLM imagination.
    - Subagent inspects every downloaded image frame (`labeled_images`),
      filters out irrelevant/low-value frames via `selected_photo_indices`,
      and researches cultural/historical context via `search_web`.
    - Never crops photographs; full compositions only.
    - Footer link is strictly verified (either from `search_web` or directly
      from the Wikimedia Commons category/file URL).
    - Zero `Any`, zero `object`.

Dependencies:
    typing, bot_core.application.pipeline.*, bot_core.infrastructure.clients.*.

Extension Point:
    Extend root category pools in `MuseumClient` or enrich subagent tools here.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    HISTORY_TAGS,
    MEDIA_ASSETS,
    RICH_SECTIONS,
    ComposerBrief,
    HistoryTag,
    MediaAsset,
    RichSection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.modifiers.earth_news import verified_footer_link
from bot_core.application.pipeline.rich_builder import (
    build_details_block,
    build_photo_or_slideshow_block,
)
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    MuseumObjectSubagentOutput,
    make_searxng_search_tool,
)
from bot_core.infrastructure.clients.museum import (
    CommonsMediaItem,
    MuseumClient,
    MuseumDiscovery,
)
from bot_core.infrastructure.clients.searxng import SearxngClient

_RECENT_OBJECTS_WINDOW: Final[int] = 80
_RECENT_CATEGORIES_WINDOW: Final[int] = 60
_PRIORITY_MUSEUM_OBJECT: Final[int] = 30
_SUBAGENT_PROMPT_NAME: Final[str] = "subagent_museum_object"
_MAX_SEARCH_CALLS: Final[int] = 6
_MAX_SUBAGENT_STEPS: Final[int] = 10


def _format_discovery_prompt(
    discovery: MuseumDiscovery,
    downloaded: tuple[tuple[CommonsMediaItem, bytes], ...],
) -> str:
    region_label = "Россия / Русский Север" if discovery.region_bucket == "russia" else "Мир"
    lines: list[str] = [
        f"Региональная ветка: {region_label}",
        f"Путь категорий Wikimedia Commons: {' → '.join(discovery.category_path)}",
        f"Конечная категория: {discovery.leaf_category}",
        f"Передано реальных фотографий (Фото 1..{len(downloaded)}): {len(downloaded)}",
        "",
        "Метаданные переданных файлов:",
    ]
    for idx, (item, _) in enumerate(downloaded, start=1):
        lines.append(f"--- Фото {idx}: {item.title} ---")
        if item.description:
            lines.append(f"Описание: {item.description}")
        if item.artist:
            lines.append(f"Автор / мастер: {item.artist}")
        if item.date_display:
            lines.append(f"Дата: {item.date_display}")
        if item.institution:
            lines.append(f"Музей / коллекция: {item.institution}")
        if item.credit:
            lines.append(f"Источник / атрибуция: {item.credit}")
    lines.append("")
    lines.append(
        "Изучи приложенные фотографии, обязательно добери живой историко-культурный контекст "
        "через `search_web`, выбери лучшие кадры в `selected_photo_indices` (отсеяв таблички, "
        "сканы или брак, если есть), подпиши каждый выбранный кадр и вызови `submit_result`."
    )
    return "\n".join(lines)


class MuseumObjectModifier:
    """Publishes one randomly walked global/Russian craft or museum discovery with VLM+web research."""

    def __init__(
        self,
        *,
        museum_client: MuseumClient,
        searxng_client: SearxngClient | None = None,
    ) -> None:
        self._museum = museum_client
        self._searxng = searxng_client

    @property
    def id(self) -> str:
        return "museum_object"

    @property
    def title_ru(self) -> str:
        return "Находка из музея"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS, MEDIA_ASSETS, RICH_SECTIONS, HISTORY_TAGS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        excluded_ids = ctx.history.values_for("museum_object_id", limit=_RECENT_OBJECTS_WINDOW)
        excluded_categories = ctx.history.values_for(
            "museum_leaf_category",
            limit=_RECENT_CATEGORIES_WINDOW,
        )
        discovery = await self._museum.discover_random_object(
            excluded_ids=excluded_ids,
            excluded_categories=excluded_categories,
            region_counts=ctx.history.counts_for("museum_region_bucket"),
            root_counts=ctx.history.counts_for("museum_root_category"),
            region_multipliers=ctx.history.multipliers_for("museum_region_bucket"),
            root_multipliers=ctx.history.multipliers_for("museum_root_category"),
        )
        downloaded_tuple = await self._museum.download_discovery_images(discovery.items)
        labeled_images = tuple(
            (f"Фото {idx} ({item.title[:60]}):", img_bytes)
            for idx, (item, img_bytes) in enumerate(downloaded_tuple, start=1)
        )
        max_idx = len(downloaded_tuple)

        def _validate_output(out: MuseumObjectSubagentOutput) -> str | None:
            selected = out.selected_photo_indices
            if len(set(selected)) != len(selected):
                return f"selected_photo_indices must not contain duplicates; got {selected}"
            if any(idx < 1 or idx > max_idx for idx in selected):
                return f"selected_photo_indices must be within 1..{max_idx}; got {selected}"
            got_captions = [item.photo_index for item in out.photo_captions]
            if len(got_captions) != len(selected) or set(got_captions) != set(selected):
                return (
                    f"photo_captions must match selected_photo_indices {list(selected)} "
                    f"exactly once; got {got_captions}"
                )
            return None

        verified_urls: set[str] = {discovery.category_url}
        for item, _ in downloaded_tuple:
            verified_urls.add(item.page_url)

        tools = (
            (
                make_searxng_search_tool(
                    self._searxng,
                    verified_urls=verified_urls,
                    max_calls=_MAX_SEARCH_CALLS,
                ),
            )
            if self._searxng is not None
            else ()
        )
        spec = SubagentSpec(
            name=self.id,
            prompt_name=_SUBAGENT_PROMPT_NAME,
            output_schema=MuseumObjectSubagentOutput,
            tools=tools,
            max_steps=_MAX_SUBAGENT_STEPS,
            post_validate=_validate_output,
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=_format_discovery_prompt(discovery, downloaded_tuple),
            labeled_images=labeled_images,
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        caption_by_idx = {item.photo_index: item.caption for item in result.photo_captions}
        media_assets: list[MediaAsset] = []
        chosen_items: list[CommonsMediaItem] = []
        for out_pos, src_idx in enumerate(result.selected_photo_indices, start=1):
            item, img_bytes = downloaded_tuple[src_idx - 1]
            chosen_items.append(item)
            caption = caption_by_idx.get(src_idx, result.title_ru if out_pos == 1 else "")
            asset = MediaAsset(
                asset_id=f"commons:{item.page_id}",
                image_bytes=img_bytes,
                filename=f"museum_{out_pos}.jpg",
                caption=caption,
                source_modifier=self.id,
            )
            media_assets.append(asset)
            ctx.bus.publish(MEDIA_ASSETS, asset)

        photo_block = build_photo_or_slideshow_block(
            media_assets,
            slideshow_caption=result.title_ru,
        )
        footer = verified_footer_link(
            label=result.source_label,
            url=result.source_url,
            verified_urls=verified_urls,
        )
        if footer is None:
            fallback_url = chosen_items[0].page_url if len(chosen_items) == 1 else discovery.category_url
            footer = ("Wikimedia Commons", fallback_url)
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=result.details_paragraphs,
            footer_link=footer,
            is_open=False,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Находка из музея: {result.title_ru}",
                blocks=(photo_block, details_block),
            ),
        )
        for item in chosen_items:
            ctx.bus.publish(
                HISTORY_TAGS,
                HistoryTag(modifier_id=self.id, key="museum_object_id", value=f"commons:{item.page_id}"),
            )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="museum_leaf_category", value=discovery.leaf_category),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="museum_root_category", value=discovery.root_category),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="museum_region_bucket", value=discovery.region_bucket),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Находка: {result.title_ru}",
                body=(
                    f"{result.brief_summary}\n"
                    "Подробности о технике, истории и ссылка на источник раскроются в сворачиваемом блоке."
                ),
                summary_label=f"находка ({discovery.leaf_category})",
                priority=_PRIORITY_MUSEUM_OBJECT,
            ),
        )
