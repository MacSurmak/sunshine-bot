"""Canonical typed artifact payloads, channel keys, and relational recipe history.

Responsibility:
    Defines immutable `ArtifactPayload` dataclasses, typed `ArtifactKey` constants
    shared across modifiers and the final composer, recipe serialization into
    `DigestFeature` triples, and relational `DigestHistory` aggregation backed by
    `digest_features JOIN daily_digests` using the single universal `feedback_multiplier`.

Invariants:
    - All artifact payloads are frozen dataclasses inheriting from `ArtifactPayload`.
    - Zero JSON parsing for digest history: all modifiers, parameters, anti-repeat tags,
      and feedback multipliers come directly from `digest_features JOIN daily_digests`.
    - Zero `Any`, zero `object`, zero module-level mutable state.

Dependencies:
    collections.abc, dataclasses, datetime, types, typing, aiogram.types,
    bot_core.application.pipeline.bus, bot_core.domain.sunshine.

Extension Point:
    Add new `ArtifactPayload` subclasses and `ArtifactKey` constants here when
    introducing new cross-modifier data channels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final

from aiogram.types import InputRichBlockUnion

from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.domain.sunshine import feedback_multiplier

_ACTIVE_PARAM_KEY: Final[str] = "active"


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
    """Structured recipe parameter persisted into `digest_features`."""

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
_EMPTY_MULTIPLIERS: Final[MappingProxyType[str, float]] = MappingProxyType({})
_EMPTY_ALL_TAG_MULTIPLIERS: Final[MappingProxyType[str, MappingProxyType[str, float]]] = (
    MappingProxyType({})
)


@dataclass(frozen=True)
class DigestHistory:
    """Strictly relational anti-repeat and universal feedback multipliers from `digest_features`."""

    recent_modifier_sets: tuple[frozenset[str], ...]
    tags_by_key: MappingProxyType[str, tuple[str, ...]]
    tag_counts_by_key: MappingProxyType[str, MappingProxyType[str, int]] = _EMPTY_ALL_TAG_COUNTS
    modifier_multipliers: MappingProxyType[str, float] = _EMPTY_MULTIPLIERS
    tag_multipliers_by_key: MappingProxyType[str, MappingProxyType[str, float]] = (
        _EMPTY_ALL_TAG_MULTIPLIERS
    )

    def values_for(self, key: str, *, limit: int | None = None) -> frozenset[str]:
        """Returns up to `limit` most recent unique parameter values recorded under `key`."""
        values = self.tags_by_key.get(key, ())
        if limit is not None:
            return frozenset(values[: max(0, limit)])
        return frozenset(values)

    def counts_for(self, key: str) -> MappingProxyType[str, int]:
        """Returns full historical occurrence counts recorded under `key`."""
        return self.tag_counts_by_key.get(key, _EMPTY_TAG_COUNTS)

    def multipliers_for(self, key: str) -> MappingProxyType[str, float]:
        """Returns universal `feedback_multiplier` values `(0.5, 2.0)` recorded under `key`."""
        return self.tag_multipliers_by_key.get(key, _EMPTY_MULTIPLIERS)


def build_digest_history(
    feature_rows: Sequence[tuple[int, str, str, str, int | None]],
) -> DigestHistory:
    """Aggregates relational `(digest_id, modifier_id, param_key, param_value, reaction)` rows."""
    digest_order: list[int] = []
    mods_by_digest: dict[int, set[str]] = {}
    reaction_by_digest: dict[int, int | None] = {}
    ordered_tags: dict[str, list[str]] = {}
    tag_counts: dict[str, dict[str, int]] = {}
    tag_reactions: dict[str, dict[str, list[int]]] = {}
    seen_tag_per_digest: dict[int, set[tuple[str, str]]] = {}

    for digest_id, modifier_id, param_key, param_value, reaction in feature_rows:
        if digest_id not in mods_by_digest:
            digest_order.append(digest_id)
            mods_by_digest[digest_id] = set()
            reaction_by_digest[digest_id] = reaction
            seen_tag_per_digest[digest_id] = set()

        mod_clean = modifier_id.strip()
        key_clean = param_key.strip()
        val_clean = param_value.strip()
        if not mod_clean or not key_clean or not val_clean:
            continue

        if key_clean == _ACTIVE_PARAM_KEY:
            mods_by_digest[digest_id].add(mod_clean)
            continue

        bucket = ordered_tags.setdefault(key_clean, [])
        if val_clean not in bucket:
            bucket.append(val_clean)
        counts_bucket = tag_counts.setdefault(key_clean, {})
        counts_bucket[val_clean] = counts_bucket.get(val_clean, 0) + 1
        pair = (key_clean, val_clean)
        if reaction is not None and pair not in seen_tag_per_digest[digest_id]:
            seen_tag_per_digest[digest_id].add(pair)
            tag_reactions.setdefault(key_clean, {}).setdefault(val_clean, []).append(reaction)

    modifier_sets: list[frozenset[str]] = []
    mod_reactions: dict[str, list[int]] = {}
    for digest_id in digest_order:
        mod_set = frozenset(mods_by_digest[digest_id])
        if not mod_set:
            continue
        modifier_sets.append(mod_set)
        rx = reaction_by_digest[digest_id]
        if rx is not None:
            for mod_id in mod_set:
                mod_reactions.setdefault(mod_id, []).append(rx)

    frozen_tags = MappingProxyType({key: tuple(vals) for key, vals in ordered_tags.items()})
    frozen_counts = MappingProxyType(
        {key: MappingProxyType(counts) for key, counts in tag_counts.items()}
    )
    frozen_mod_mults = MappingProxyType(
        {mod_id: feedback_multiplier(rxs) for mod_id, rxs in mod_reactions.items()}
    )
    frozen_tag_mults = MappingProxyType(
        {
            key: MappingProxyType(
                {val: feedback_multiplier(rxs) for val, rxs in val_map.items()}
            )
            for key, val_map in tag_reactions.items()
        }
    )
    return DigestHistory(
        recent_modifier_sets=tuple(modifier_sets),
        tags_by_key=frozen_tags,
        tag_counts_by_key=frozen_counts,
        modifier_multipliers=frozen_mod_mults,
        tag_multipliers_by_key=frozen_tag_mults,
    )


def build_recipe_features(
    *,
    modifier_ids: Sequence[str],
    history_tags: Sequence[HistoryTag],
    nickname: NicknameSelection | None = None,
) -> tuple[tuple[str, str, str], ...]:
    """Builds deduplicated `(modifier_id, param_key, param_value)` recipe rows for `DigestFeature`."""
    rows: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(mod_id: str, key: str, val: str) -> None:
        triple = (mod_id.strip(), key.strip(), val.strip())
        if not triple[0] or not triple[1] or not triple[2] or triple in seen:
            return
        seen.add(triple)
        rows.append(triple)

    for mod_id in modifier_ids:
        _add(mod_id, _ACTIVE_PARAM_KEY, "1")

    if nickname is not None and nickname.base_word.strip():
        _add("nickname", _ACTIVE_PARAM_KEY, "1")
        _add("nickname", "word", nickname.base_word.strip().lower())
        if nickname.display_word.strip():
            _add("nickname", "display_word", nickname.display_word.strip().lower())
        if nickname.word_source.strip() and nickname.word_source.strip() != "none":
            _add("nickname", "word_source", nickname.word_source.strip().lower())

    for tag in history_tags:
        _add(tag.modifier_id, tag.key, tag.value)

    return tuple(rows)
