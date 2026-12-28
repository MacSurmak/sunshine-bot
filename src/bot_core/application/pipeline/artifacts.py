"""Canonical typed artifact payloads, channel keys, and digest history parsing.

Responsibility:
    Defines immutable `ArtifactPayload` dataclasses, typed `ArtifactKey` constants
    shared across modifiers and the final composer, and structured anti-repeat
    history extraction from `daily_digests.weather_json`.

Invariants:
    - All artifact payloads are frozen dataclasses inheriting from `ArtifactPayload`.
    - Anti-repeat history extracts only structured tags (modifier IDs, world city
      countries/zones, Immich asset IDs, science DOIs) — never verbatim past prose.
    - Zero `Any`, zero `object`, zero module-level mutable state.

Dependencies:
    collections.abc, dataclasses, datetime, json, typing, aiogram.types,
    bot_core.application.pipeline.bus, bot_core.domain.formatting.

Extension Point:
    Add new `ArtifactPayload` subclasses and `ArtifactKey` constants here when
    introducing new cross-modifier data channels.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final

from aiogram.types import InputRichBlockUnion

from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.domain.formatting import JsonValue


@dataclass(frozen=True)
class GeoTarget(ArtifactPayload):
    """Geographic location published by any modifier for weather, maps, or routing."""

    label: str
    lat: float | None
    lon: float | None
    query_city: str | None
    role: str
    source_modifier: str
    extra_meta: str = ""
    placement_hint: str = ""
    dedup_near_existing: bool = False


@dataclass(frozen=True)
class MediaAsset(ArtifactPayload):
    """Prepared visual media asset published by photo or chart modifiers."""

    asset_id: str
    image_bytes: bytes
    filename: str
    caption: str
    source_modifier: str
    shot_at: datetime | None = None


@dataclass(frozen=True)
class WeatherReport(ArtifactPayload):
    """Structured per-location weather summary produced by weather modifiers."""

    label: str
    role: str
    temp_c: int | None
    temp_min_c: int | None
    temp_max_c: int | None
    feels_like_c: int | None
    description: str
    climate_mean_c: float | None
    anomaly_c: float | None
    is_forecast: bool


@dataclass(frozen=True)
class ComposerBrief(ArtifactPayload):
    """Structured textual context block that the final DigestComposer must read."""

    modifier_id: str
    heading: str
    body: str
    summary_label: str = ""
    priority: int = 50


@dataclass(frozen=True)
class RichSection(ArtifactPayload):
    """Ready-to-embed Telegram Rich Message section placed inline by DigestComposer."""

    section_id: str
    title: str
    blocks: tuple[InputRichBlockUnion, ...]


@dataclass(frozen=True)
class HistoryTag(ArtifactPayload):
    """Structured anti-repeat metadata tag persisted into `daily_digests.weather_json`."""

    modifier_id: str
    key: str
    value: str


@dataclass(frozen=True)
class NicknameSelection(ArtifactPayload):
    """Selected nickname and shortlist telemetry published by the nickname modifier."""

    base_word: str
    display_word: str
    word_source: str
    offered_words: tuple[str, ...]
    batches: tuple[tuple[tuple[str, str], ...], ...]


GEO_TARGETS: Final[ArtifactKey[GeoTarget]] = ArtifactKey(
    name="geo_targets",
    payload_type=GeoTarget,
)
MEDIA_ASSETS: Final[ArtifactKey[MediaAsset]] = ArtifactKey(
    name="media_assets",
    payload_type=MediaAsset,
)
WEATHER_REPORTS: Final[ArtifactKey[WeatherReport]] = ArtifactKey(
    name="weather_reports",
    payload_type=WeatherReport,
)
COMPOSER_BRIEFS: Final[ArtifactKey[ComposerBrief]] = ArtifactKey(
    name="composer_briefs",
    payload_type=ComposerBrief,
)
RICH_SECTIONS: Final[ArtifactKey[RichSection]] = ArtifactKey(
    name="rich_sections",
    payload_type=RichSection,
)
HISTORY_TAGS: Final[ArtifactKey[HistoryTag]] = ArtifactKey(
    name="history_tags",
    payload_type=HistoryTag,
)
NICKNAME_SELECTIONS: Final[ArtifactKey[NicknameSelection]] = ArtifactKey(
    name="nickname_selections",
    payload_type=NicknameSelection,
)


_EMPTY_TAG_COUNTS: Final[MappingProxyType[str, int]] = MappingProxyType({})
_EMPTY_ALL_TAG_COUNTS: Final[MappingProxyType[str, MappingProxyType[str, int]]] = MappingProxyType({})


@dataclass(frozen=True)
class DigestHistory:
    """Strictly generic structured anti-repeat metadata parsed from historical `daily_digests`."""

    recent_modifier_sets: tuple[frozenset[str], ...]
    tags_by_key: MappingProxyType[str, tuple[str, ...]]
    tag_counts_by_key: MappingProxyType[str, MappingProxyType[str, int]] = _EMPTY_ALL_TAG_COUNTS

    def values_for(self, key: str, *, limit: int | None = None) -> frozenset[str]:
        """Returns up to `limit` most recent unique tag values recorded under `key`."""
        values = self.tags_by_key.get(key, ())
        if limit is not None:
            return frozenset(values[: max(0, limit)])
        return frozenset(values)

    def counts_for(self, key: str) -> MappingProxyType[str, int]:
        """Returns full historical occurrence counts recorded under `key`."""
        return self.tag_counts_by_key.get(key, _EMPTY_TAG_COUNTS)


def _iter_json_dicts(blobs: Sequence[str]) -> Iterator[dict[str, JsonValue]]:
    """Yields valid JSON objects from `weather_json` blobs, skipping malformed entries."""
    for blob in blobs:
        try:
            raw: JsonValue = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            yield raw


def parse_digest_history(weather_json_blobs: Sequence[str]) -> DigestHistory:
    """Extracts generic modifier sets and keyed anti-repeat tags from `daily_digests.weather_json`."""
    modifier_sets: list[frozenset[str]] = []
    ordered_tags: dict[str, list[str]] = {}
    tag_counts: dict[str, dict[str, int]] = {}

    for data in _iter_json_dicts(weather_json_blobs):
        raw_mods = data.get("modifiers")
        if isinstance(raw_mods, list):
            parsed = frozenset(
                entry.strip() for entry in raw_mods if isinstance(entry, str) and entry.strip()
            )
            if parsed:
                modifier_sets.append(parsed)

        raw_tags = data.get("history_tags")
        if isinstance(raw_tags, list):
            for entry in raw_tags:
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("key"), str)
                    and isinstance(entry.get("value"), str)
                ):
                    key = str(entry["key"]).strip()
                    val = str(entry["value"]).strip()
                    if key and val:
                        bucket = ordered_tags.setdefault(key, [])
                        if val not in bucket:
                            bucket.append(val)
                        counts_bucket = tag_counts.setdefault(key, {})
                        counts_bucket[val] = counts_bucket.get(val, 0) + 1

    frozen_tags = MappingProxyType({key: tuple(vals) for key, vals in ordered_tags.items()})
    frozen_counts = MappingProxyType(
        {key: MappingProxyType(counts) for key, counts in tag_counts.items()}
    )
    return DigestHistory(
        recent_modifier_sets=tuple(modifier_sets),
        tags_by_key=frozen_tags,
        tag_counts_by_key=frozen_counts,
    )


def serialize_run_metadata(
    *,
    modifier_ids: Sequence[str],
    history_tags: Sequence[HistoryTag],
) -> str:
    """Serializes structured run metadata for `daily_digests.weather_json` anti-repeat storage."""
    payload: dict[str, JsonValue] = {
        "modifiers": list(modifier_ids),
        "history_tags": [
            {"modifier_id": tag.modifier_id, "key": tag.key, "value": tag.value}
            for tag in history_tags
        ],
    }
    return json.dumps(payload, ensure_ascii=False)
