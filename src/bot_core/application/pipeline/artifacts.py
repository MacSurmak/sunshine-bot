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
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final

from aiogram.types import InputRichBlockUnion

from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.domain.formatting import JsonValue
from bot_core.domain.sunshine import DigestReaction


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


_BAYESIAN_PRIOR_WEIGHT: Final[float] = 5.0
_RATED_REACTIONS: Final[frozenset[str]] = frozenset(
    {DigestReaction.LIKE.value, DigestReaction.OK.value, DigestReaction.MEH.value}
)
_EMPTY_TAG_COUNTS: Final[MappingProxyType[str, int]] = MappingProxyType({})
_EMPTY_ALL_TAG_COUNTS: Final[MappingProxyType[str, MappingProxyType[str, int]]] = MappingProxyType({})
_EMPTY_SCORES: Final[MappingProxyType[str, float]] = MappingProxyType({})
_EMPTY_ALL_TAG_SCORES: Final[MappingProxyType[str, MappingProxyType[str, float]]] = MappingProxyType({})


@dataclass(frozen=True)
class DigestHistory:
    """Strictly generic anti-repeat and feedback-score metadata parsed from `daily_digests`."""

    recent_modifier_sets: tuple[frozenset[str], ...]
    tags_by_key: MappingProxyType[str, tuple[str, ...]]
    tag_counts_by_key: MappingProxyType[str, MappingProxyType[str, int]] = _EMPTY_ALL_TAG_COUNTS
    modifier_scores: MappingProxyType[str, float] = _EMPTY_SCORES
    tag_scores_by_key: MappingProxyType[str, MappingProxyType[str, float]] = _EMPTY_ALL_TAG_SCORES

    def values_for(self, key: str, *, limit: int | None = None) -> frozenset[str]:
        """Returns up to `limit` most recent unique tag values recorded under `key`."""
        values = self.tags_by_key.get(key, ())
        if limit is not None:
            return frozenset(values[: max(0, limit)])
        return frozenset(values)

    def counts_for(self, key: str) -> MappingProxyType[str, int]:
        """Returns full historical occurrence counts recorded under `key`."""
        return self.tag_counts_by_key.get(key, _EMPTY_TAG_COUNTS)

    def scores_for(self, key: str) -> MappingProxyType[str, float]:
        """Returns smoothed Bayesian feedback scores `(-1, +1)` recorded under `key`."""
        return self.tag_scores_by_key.get(key, _EMPTY_SCORES)


def _iter_json_dicts_with_reactions(
    blobs: Sequence[str],
    reactions: Sequence[str],
) -> Iterator[tuple[dict[str, JsonValue], str]]:
    """Yields `(parsed_dict, reaction)` pairs from `weather_json` blobs, skipping malformed JSON."""
    for idx, blob in enumerate(blobs):
        try:
            raw: JsonValue = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            reaction = reactions[idx] if idx < len(reactions) else ""
            yield raw, reaction


def _record_feedback(stats: dict[str, list[int]], key: str, reaction: str) -> None:
    if reaction not in _RATED_REACTIONS:
        return
    entry = stats.setdefault(key, [0, 0, 0])
    if reaction == DigestReaction.LIKE.value:
        entry[0] += 1
    elif reaction == DigestReaction.MEH.value:
        entry[1] += 1
    entry[2] += 1


def _compute_bayesian_scores(stats: Mapping[str, list[int]]) -> MappingProxyType[str, float]:
    return MappingProxyType(
        {
            key: (likes - mehs) / (rated + _BAYESIAN_PRIOR_WEIGHT)
            for key, (likes, mehs, rated) in stats.items()
            if rated > 0
        }
    )


def _extract_history_tags(
    raw_tags: JsonValue,
    *,
    reaction: str,
    ordered_tags: dict[str, list[str]],
    tag_counts: dict[str, dict[str, int]],
    tag_stats: dict[str, dict[str, list[int]]],
) -> None:
    if not isinstance(raw_tags, list):
        return
    seen_in_digest: set[tuple[str, str]] = set()
    for entry in raw_tags:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("key"), str)
            or not isinstance(entry.get("value"), str)
        ):
            continue
        key = str(entry["key"]).strip()
        val = str(entry["value"]).strip()
        if not key or not val:
            continue
        bucket = ordered_tags.setdefault(key, [])
        if val not in bucket:
            bucket.append(val)
        counts_bucket = tag_counts.setdefault(key, {})
        counts_bucket[val] = counts_bucket.get(val, 0) + 1
        pair = (key, val)
        if pair not in seen_in_digest:
            seen_in_digest.add(pair)
            _record_feedback(tag_stats.setdefault(key, {}), val, reaction)


def parse_digest_history(
    weather_json_blobs: Sequence[str],
    *,
    reactions: Sequence[str] = (),
) -> DigestHistory:
    """Extracts modifier sets, keyed anti-repeat tags, and Bayesian reaction scores."""
    modifier_sets: list[frozenset[str]] = []
    ordered_tags: dict[str, list[str]] = {}
    tag_counts: dict[str, dict[str, int]] = {}
    mod_stats: dict[str, list[int]] = {}
    tag_stats: dict[str, dict[str, list[int]]] = {}

    for data, reaction in _iter_json_dicts_with_reactions(weather_json_blobs, reactions):
        raw_mods = data.get("modifiers")
        if isinstance(raw_mods, list):
            parsed = frozenset(
                entry.strip() for entry in raw_mods if isinstance(entry, str) and entry.strip()
            )
            if parsed:
                modifier_sets.append(parsed)
                for mod_id in parsed:
                    _record_feedback(mod_stats, mod_id, reaction)

        _extract_history_tags(
            data.get("history_tags"),
            reaction=reaction,
            ordered_tags=ordered_tags,
            tag_counts=tag_counts,
            tag_stats=tag_stats,
        )

    frozen_tags = MappingProxyType({key: tuple(vals) for key, vals in ordered_tags.items()})
    frozen_counts = MappingProxyType(
        {key: MappingProxyType(counts) for key, counts in tag_counts.items()}
    )
    frozen_mod_scores = _compute_bayesian_scores(mod_stats)
    frozen_tag_scores = MappingProxyType(
        {key: _compute_bayesian_scores(vals) for key, vals in tag_stats.items()}
    )
    return DigestHistory(
        recent_modifier_sets=tuple(modifier_sets),
        tags_by_key=frozen_tags,
        tag_counts_by_key=frozen_counts,
        modifier_scores=frozen_mod_scores,
        tag_scores_by_key=frozen_tag_scores,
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
