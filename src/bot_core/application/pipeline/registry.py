"""Dynamic ModifierRegistry and anti-repeat declarative slot selection.

Responsibility:
    Holds the active set of registered `ModifierAdapter` plugins, resolves
    modifier subsets for declarative `DigestSlotSettings` (required + random pool
    with anti-repeat cooldown and same-day exclusions), and exposes modifier
    metadata dynamically to the Telegram test checklist UI.

Invariants:
    - Zero hardcoded modifier ID lists in UI handlers or `DigestService`.
    - Duplicate modifier registrations fail fast with `ValueError`.
    - Random pool selection uses `secrets.randbelow` (cryptographically unbiased).
    - Zero `Any`, zero `object`.

Dependencies:
    collections.abc, dataclasses, itertools, secrets,
    bot_core.application.pipeline.bus, bot_core.application.pipeline.context.

Extension Point:
    Register any new `ModifierAdapter` instance via `registry.register(adapter)`
    and reference its `id` in `config.yaml` `digest.slots`.
"""

from __future__ import annotations

import itertools
import secrets
from collections.abc import Sequence
from dataclasses import dataclass

from bot_core.application.pipeline.bus import ModifierAdapter
from bot_core.application.pipeline.context import PipelineContext


@dataclass(frozen=True)
class ModifierDescriptor:
    """Public UI metadata for one registered modifier."""

    id: str
    title_ru: str


def _shuffled_copy(items: list[str]) -> list[str]:
    """Returns a cryptographically shuffled copy of `items` using Fisher-Yates."""
    shuffled = list(items)
    for idx in range(len(shuffled) - 1, 0, -1):
        swap_idx = secrets.randbelow(idx + 1)
        shuffled[idx], shuffled[swap_idx] = shuffled[swap_idx], shuffled[idx]
    return shuffled


class ModifierRegistry:
    """Ordered registry of all active `ModifierAdapter` plugins."""

    def __init__(self, adapters: Sequence[ModifierAdapter[PipelineContext]] | None = None) -> None:
        self._adapters: dict[str, ModifierAdapter[PipelineContext]] = {}
        if adapters is not None:
            for adapter in adapters:
                self.register(adapter)

    def register(self, adapter: ModifierAdapter[PipelineContext]) -> None:
        """Registers a modifier adapter, failing fast on duplicate IDs."""
        if adapter.id in self._adapters:
            msg = f"Duplicate modifier registration: '{adapter.id}'"
            raise ValueError(msg)
        self._adapters[adapter.id] = adapter

    def all_ids(self) -> tuple[str, ...]:
        """Returns all registered modifier IDs in registration order."""
        return tuple(self._adapters.keys())

    def descriptors(self) -> tuple[ModifierDescriptor, ...]:
        """Returns UI descriptors for all registered modifiers."""
        return tuple(
            ModifierDescriptor(id=adapter.id, title_ru=adapter.title_ru)
            for adapter in self._adapters.values()
        )

    def resolve(self, modifier_ids: Sequence[str]) -> tuple[ModifierAdapter[PipelineContext], ...]:
        """Resolves requested modifier IDs into registered adapters in order (deduplicated)."""
        seen: set[str] = set()
        resolved: list[ModifierAdapter[PipelineContext]] = []
        for mod_id in modifier_ids:
            if mod_id in seen:
                continue
            adapter = self._adapters.get(mod_id)
            if adapter is not None:
                seen.add(mod_id)
                resolved.append(adapter)
        return tuple(resolved)

    def select_for_slot(
        self,
        *,
        required: Sequence[str],
        random_pool: Sequence[str],
        random_min: int,
        random_max: int,
        recent_sets: Sequence[frozenset[str]],
        exclude_ids: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """Selects required modifiers plus an anti-repeat random subset from `random_pool`."""
        selected: list[str] = [mod_id for mod_id in required if mod_id in self._adapters]
        selected_set = set(selected)

        pool = [
            mod_id
            for mod_id in random_pool
            if mod_id in self._adapters and mod_id not in selected_set
        ]
        if not pool or random_max <= 0:
            return tuple(selected)

        eligible = [mod_id for mod_id in pool if mod_id not in exclude_ids]
        active_pool = eligible if eligible else pool

        hi = min(random_max, len(active_pool))
        lo = min(max(0, random_min), hi)
        target_count = lo if lo == hi else lo + secrets.randbelow(hi - lo + 1)
        if target_count <= 0:
            return tuple(selected)

        shuffled = _shuffled_copy(active_pool)
        recent_window = recent_sets[:3]
        best_pick: tuple[str, ...] = ()
        best_penalty = 10**9

        for combo in itertools.combinations(shuffled, target_count):
            combo_set = frozenset(combo)
            penalty = sum(
                (3 - idx) * len(combo_set & hist_set)
                for idx, hist_set in enumerate(recent_window)
            )
            if penalty < best_penalty:
                best_penalty = penalty
                best_pick = combo
                if penalty == 0:
                    break

        selected.extend(best_pick)
        return tuple(selected)
