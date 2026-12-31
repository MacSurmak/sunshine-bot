"""Museum artifact showcase DAG modifier (`museum_object`).

Responsibility:
    Picks a public-domain museum object (porcelain, folk decor, textiles,
    botanical/book graphics, miniatures) via `MuseumClient`, downloads 1..4 real
    angles without artificial cropping, runs `subagent_museum_object` to craft a
    warm, non-academic Russian description strictly grounded in museum metadata,
    and publishes a photo/carousel + collapsible details card.

Invariants:
    - Strictly stateless; artifact anti-repeat comes from `ctx.history`.
    - Never crops museum photography; full compositions only.
    - Footer link always points to the verbatim museum catalog URL returned by API.
    - Zero `Any`, zero `object`.

Dependencies:
    typing, bot_core.application.pipeline.*, bot_core.infrastructure.clients.museum.

Extension Point:
    Extend with additional curated museum providers or visual metadata fields.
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
from bot_core.application.pipeline.rich_builder import (
    build_details_block,
    build_photo_or_slideshow_block,
)
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import MuseumObjectSubagentOutput
from bot_core.infrastructure.clients.museum import MuseumArtifact, MuseumClient

_RECENT_OBJECTS_WINDOW: Final[int] = 60
_PRIORITY_MUSEUM_OBJECT: Final[int] = 30
_SUBAGENT_PROMPT_NAME: Final[str] = "subagent_museum_object"


def _format_artifact_prompt(artifact: MuseumArtifact, *, photo_count: int) -> str:
    lines: list[str] = [
        f"Музей: {artifact.museum_name}",
        f"Название (оригинал): {artifact.title}",
    ]
    if artifact.date_display:
        lines.append(f"Датировка: {artifact.date_display}")
    if artifact.origin:
        lines.append(f"Происхождение / культура: {artifact.origin}")
    if artifact.artist:
        lines.append(f"Автор / мастерская: {artifact.artist}")
    if artifact.medium:
        lines.append(f"Материал и техника: {artifact.medium}")
    if artifact.dimensions:
        lines.append(f"Размеры: {artifact.dimensions}")
    if artifact.department:
        lines.append(f"Отдел: {artifact.department}")
    lines.append(f"Количество фотографий в карусели: {photo_count}")
    lines.append("Подготовь лёгкое тёплое описание экспоната и вызови `submit_result`.")
    return "\n".join(lines)


class MuseumObjectModifier:
    """Publishes one verified public-domain museum artifact with a photo/carousel and details card."""

    def __init__(self, *, museum_client: MuseumClient) -> None:
        self._museum = museum_client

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
        artifact = await self._museum.pick_random_object(excluded_ids=excluded_ids)
        images = await self._museum.download_images(artifact.image_urls)

        spec = SubagentSpec(
            name=self.id,
            prompt_name=_SUBAGENT_PROMPT_NAME,
            output_schema=MuseumObjectSubagentOutput,
            tools=(),
            max_steps=3,
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=_format_artifact_prompt(artifact, photo_count=len(images)),
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        media_assets: list[MediaAsset] = []
        for idx, img_bytes in enumerate(images, start=1):
            caption = result.title_ru if idx == 1 and len(images) == 1 else ""
            asset = MediaAsset(
                asset_id=f"{artifact.unique_id}:{idx}",
                image_bytes=img_bytes,
                filename=f"museum_{idx}.jpg",
                caption=caption,
                source_modifier=self.id,
            )
            media_assets.append(asset)
            ctx.bus.publish(MEDIA_ASSETS, asset)

        photo_block = build_photo_or_slideshow_block(
            media_assets,
            slideshow_caption=result.title_ru,
        )
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=result.details_paragraphs,
            footer_link=(artifact.museum_name, artifact.object_url),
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
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="museum_object_id", value=artifact.unique_id),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Находка из музея: {result.title_ru}",
                body=(
                    f"Музей: {artifact.museum_name}.\n"
                    f"{result.brief_summary}\n"
                    "Подробности об экспонате и ссылка на каталог музея раскроются в сворачиваемом блоке."
                ),
                summary_label=f"находка из музея ({artifact.unique_id})",
                priority=_PRIORITY_MUSEUM_OBJECT,
            ),
        )
