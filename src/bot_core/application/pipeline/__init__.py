"""Unified v3.0 Modifier DAG pipeline package.

Responsibility:
    Exports the generic `ArtifactBus`, topological DAG scheduler, canonical
    typed artifacts, `SubagentRunner`, `RichMessage` builder, and
    `ModifierRegistry`. Concrete modifier adapters live in `core_modifiers`
    and `thematic_modifiers` to prevent circular imports with application helpers.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    HISTORY_TAGS,
    MEDIA_ASSETS,
    NICKNAME_SELECTIONS,
    RICH_SECTIONS,
    WEATHER_REPORTS,
    ComposerBrief,
    DigestHistory,
    GeoTarget,
    HistoryTag,
    MediaAsset,
    NicknameSelection,
    RichSection,
    WeatherReport,
    parse_digest_history,
    serialize_run_metadata,
)
from bot_core.application.pipeline.bus import (
    ArtifactBus,
    ArtifactKey,
    ArtifactPayload,
    ArtifactTypeError,
    DagCycleError,
    DagExecutionReport,
    ModifierAdapter,
    PipelineRunContext,
    resolve_dag_layers,
    run_modifier_dag,
)
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.registry import ModifierDescriptor, ModifierRegistry
from bot_core.application.pipeline.rich_builder import (
    ComposedBlock,
    ComposedDigest,
    build_details_block,
    build_map_block,
    build_photo_or_slideshow_block,
    build_rich_digest,
    html_to_rich_text,
    render_composed_digest_html,
)
from bot_core.application.pipeline.subagent import (
    SubagentError,
    SubagentRunner,
    SubagentSpec,
    SubagentTool,
)

__all__: Final[tuple[str, ...]] = (
    "COMPOSER_BRIEFS",
    "GEO_TARGETS",
    "HISTORY_TAGS",
    "MEDIA_ASSETS",
    "NICKNAME_SELECTIONS",
    "RICH_SECTIONS",
    "WEATHER_REPORTS",
    "ArtifactBus",
    "ArtifactKey",
    "ArtifactPayload",
    "ArtifactTypeError",
    "ComposedBlock",
    "ComposedDigest",
    "ComposerBrief",
    "DagCycleError",
    "DagExecutionReport",
    "DigestHistory",
    "GeoTarget",
    "HistoryTag",
    "MediaAsset",
    "ModifierAdapter",
    "ModifierDescriptor",
    "ModifierRegistry",
    "NicknameSelection",
    "PipelineContext",
    "PipelineRunContext",
    "RichSection",
    "SubagentError",
    "SubagentRunner",
    "SubagentSpec",
    "SubagentTool",
    "WeatherReport",
    "build_details_block",
    "build_map_block",
    "build_photo_or_slideshow_block",
    "build_rich_digest",
    "html_to_rich_text",
    "parse_digest_history",
    "render_composed_digest_html",
    "resolve_dag_layers",
    "run_modifier_dag",
    "serialize_run_metadata",
)
