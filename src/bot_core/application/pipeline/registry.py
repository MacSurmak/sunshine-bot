"""Dynamic ModifierRegistry with automatic DAG dependency resolution.

Responsibility:
    Holds the active set of registered `ModifierAdapter` plugins, resolves
    requested modifier IDs while automatically pulling in missing data-source
    producers for any unsatisfied consumed `ArtifactKey` (e.g. `saved_places`
    for `GEO_TARGETS`), and exposes modifier metadata dynamically to the UI.

Invariants:
    - Zero hardcoded modifier ID lists in UI handlers or `DigestService`.
    - Duplicate modifier registrations fail fast with `ValueError`.
    - Automatic dependency resolution only pulls zero-dependency (`consumes == ()`)
      producers to keep the DAG strictly acyclic and deterministic.
    - Zero `Any`, zero `object`.

Dependencies:
    collections.abc, dataclasses, bot_core.application.pipeline.bus,
    bot_core.application.pipeline.context.

Extension Point:
    Register any new `ModifierAdapter` instance via `registry.register(adapter)`
    and reference its `id` in `config.yaml` `digest.modifiers`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload, ModifierAdapter
from bot_core.application.pipeline.context import PipelineContext


@dataclass(frozen=True)
class ModifierDescriptor:
    """Public UI metadata for one registered modifier."""

    id: str
    title_ru: str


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

    def title_for(self, mod_id: str) -> str:
        """Returns the human-readable Russian title for `mod_id`, falling back to `mod_id`."""
        adapter = self._adapters.get(mod_id)
        return adapter.title_ru if adapter is not None else mod_id

    def descriptors(self) -> tuple[ModifierDescriptor, ...]:
        """Returns UI descriptors for all registered modifiers."""
        return tuple(
            ModifierDescriptor(id=adapter.id, title_ru=adapter.title_ru)
            for adapter in self._adapters.values()
        )

    def resolve(self, modifier_ids: Sequence[str]) -> tuple[ModifierAdapter[PipelineContext], ...]:
        """Resolves requested IDs and auto-pulls zero-dependency producers for consumed keys."""
        seen: set[str] = set()
        resolved: list[ModifierAdapter[PipelineContext]] = []
        for mod_id in modifier_ids:
            if mod_id in seen:
                continue
            adapter = self._adapters.get(mod_id)
            if adapter is not None:
                seen.add(mod_id)
                resolved.append(adapter)

        produced_keys: set[ArtifactKey[ArtifactPayload]] = {
            key for adapter in resolved for key in adapter.produces
        }
        consumed_keys: set[ArtifactKey[ArtifactPayload]] = {
            key for adapter in resolved for key in adapter.consumes
        }
        missing_keys = consumed_keys - produced_keys
        if missing_keys:
            extras: list[ModifierAdapter[PipelineContext]] = []
            for candidate in self._adapters.values():
                if candidate.id in seen or candidate.consumes:
                    continue
                if any(key in missing_keys for key in candidate.produces):
                    seen.add(candidate.id)
                    extras.append(candidate)
            resolved = extras + resolved
        return tuple(resolved)
