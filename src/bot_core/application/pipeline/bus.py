"""Strictly generic typed ArtifactBus and topological Modifier DAG engine.

Responsibility:
    Provides a domain-agnostic blackboard (`ArtifactBus`) keyed by typed
    `ArtifactKey[T]` descriptors and a deterministic topological layer scheduler
    (`resolve_dag_layers`, `run_modifier_dag`) for equal `ModifierAdapter` plugins.

Invariants:
    - Zero domain-specific fields or branches in the bus or scheduler; any
      modifier can publish to or consume from any typed channel.
    - Every published payload is validated against `key.payload_type` fail-fast.
    - Cyclic modifier dependencies raise `DagCycleError` before execution starts.
    - Zero `Any`, zero `object`, zero module-level mutable state.

Dependencies:
    abc, asyncio, collections, dataclasses, typing, loguru, bot_core.domain.exceptions.

Extension Point:
    Define new `ArtifactPayload` subclasses and `ArtifactKey` constants in
    `artifacts.py` and implement `ModifierAdapter` plugins without changing this module.
"""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from loguru import logger

from bot_core.domain.exceptions import BotCoreError


class DagCycleError(BotCoreError):
    """Raised when active modifier dependencies form a cycle."""


class ArtifactTypeError(BotCoreError):
    """Raised when a modifier publishes a payload incompatible with an ArtifactKey."""


@dataclass(frozen=True)
class ArtifactPayload:
    """Base marker type for all immutable artifacts published on `ArtifactBus`."""


class ArtifactKey[T: ArtifactPayload]:
    """Immutable covariant typed channel descriptor for `ArtifactBus`."""

    __slots__ = ("_name", "_payload_type")

    def __init__(self, name: str, payload_type: type[T]) -> None:
        self._name = name
        self._payload_type = payload_type

    @property
    def name(self) -> str:
        """Stable unique channel name."""
        return self._name

    @property
    def payload_type(self) -> type[T]:
        """Expected immutable payload class for runtime type enforcement."""
        return self._payload_type

    def __repr__(self) -> str:
        return f"ArtifactKey(name={self._name!r}, payload_type={self._payload_type.__name__})"

    def __hash__(self) -> int:
        return hash((self._name, self._payload_type))


class ArtifactBus:
    """In-memory typed publish/subscribe blackboard for a single pipeline run."""

    def __init__(self) -> None:
        self._channels: dict[str, list[ArtifactPayload]] = {}

    def publish[T: ArtifactPayload](self, key: ArtifactKey[T], item: T) -> None:
        """Appends a type-checked artifact to channel `key`."""
        if not isinstance(item, key.payload_type):
            msg = (
                f"Artifact channel '{key.name}' expects {key.payload_type.__name__}, "
                f"got {type(item).__name__}"
            )
            raise ArtifactTypeError(msg)
        bucket = self._channels.get(key.name)
        if bucket is None:
            self._channels[key.name] = [item]
            return
        bucket.append(item)

    def get[T: ArtifactPayload](self, key: ArtifactKey[T]) -> tuple[T, ...]:
        """Returns all artifacts published on channel `key` in insertion order."""
        raw = self._channels.get(key.name)
        if raw is None:
            return ()
        return tuple(item for item in raw if isinstance(item, key.payload_type))

    def has(self, key: ArtifactKey[ArtifactPayload]) -> bool:
        """Returns True if at least one artifact has been published on channel `key`."""
        raw = self._channels.get(key.name)
        return bool(raw)

    def channel_names(self) -> tuple[str, ...]:
        """Returns all channel names that currently hold at least one artifact."""
        return tuple(name for name, items in self._channels.items() if items)


class PipelineRunContext(Protocol):
    """Minimal context protocol required by the generic DAG runner."""

    @property
    @abstractmethod
    def bus(self) -> ArtifactBus:
        """Returns the shared `ArtifactBus` for the current run."""


class ModifierAdapter[CtxT: PipelineRunContext](Protocol):
    """Uniform plugin protocol implemented by every digest modifier."""

    @property
    @abstractmethod
    def id(self) -> str:
        """Unique stable identifier for config, DB history, and UI checklists."""

    @property
    @abstractmethod
    def title_ru(self) -> str:
        """Human-readable Russian title shown in admin UI and execution trace."""

    @property
    @abstractmethod
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        """Typed channels this modifier may publish artifacts to."""

    @property
    @abstractmethod
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        """Typed channels this modifier reads from upstream producers."""

    @property
    @abstractmethod
    def auto_provide(self) -> bool:
        """Whether `ModifierRegistry.resolve` may auto-pull this foundation provider."""

    @abstractmethod
    async def run(self, ctx: CtxT) -> None:
        """Executes modifier logic and publishes resulting artifacts to `ctx.bus`."""


@dataclass(frozen=True)
class DagExecutionReport:
    """Summary of modifier execution outcomes across all topological layers."""

    layer_ids: tuple[tuple[str, ...], ...]
    succeeded_ids: tuple[str, ...]
    failed_ids: tuple[str, ...]


@dataclass(frozen=True)
class _DagGraph[CtxT: PipelineRunContext]:
    """Internal indexed dependency graph for Kahn topological layering."""

    by_id: dict[str, ModifierAdapter[CtxT]]
    order_index: dict[str, int]
    in_degree: dict[str, int]
    dependents: dict[str, set[str]]


def _build_dag_graph[CtxT: PipelineRunContext](
    adapters: Sequence[ModifierAdapter[CtxT]],
) -> _DagGraph[CtxT]:
    """Builds producer-to-consumer edges and in-degree counts for `adapters`."""
    by_id: dict[str, ModifierAdapter[CtxT]] = {}
    order_index: dict[str, int] = {}
    producers_by_channel: dict[str, list[str]] = {}

    for idx, adapter in enumerate(adapters):
        if adapter.id in by_id:
            msg = f"Duplicate modifier id in DAG: '{adapter.id}'"
            raise DagCycleError(msg)
        by_id[adapter.id] = adapter
        order_index[adapter.id] = idx
        for channel in adapter.produces:
            producers_by_channel.setdefault(channel.name, []).append(adapter.id)

    in_degree: dict[str, int] = {adapter.id: 0 for adapter in adapters}
    dependents: dict[str, set[str]] = {adapter.id: set() for adapter in adapters}

    for adapter in adapters:
        upstream_ids: set[str] = {
            producer_id
            for channel in adapter.consumes
            for producer_id in producers_by_channel.get(channel.name, ())
            if producer_id != adapter.id
        }
        for producer_id in upstream_ids:
            dependents[producer_id].add(adapter.id)
            in_degree[adapter.id] += 1

    return _DagGraph(
        by_id=by_id,
        order_index=order_index,
        in_degree=in_degree,
        dependents=dependents,
    )


def resolve_dag_layers[CtxT: PipelineRunContext](
    adapters: Sequence[ModifierAdapter[CtxT]],
) -> tuple[tuple[ModifierAdapter[CtxT], ...], ...]:
    """Partitions active modifiers into parallelizable topological layers via Kahn's algorithm."""
    if not adapters:
        return ()

    graph = _build_dag_graph(adapters)
    ready: deque[str] = deque(
        sorted(
            (mod_id for mod_id, deg in graph.in_degree.items() if deg == 0),
            key=lambda mod_id: graph.order_index[mod_id],
        )
    )
    layers: list[tuple[ModifierAdapter[CtxT], ...]] = []
    visited_count = 0

    while ready:
        current_ids = list(ready)
        ready.clear()
        layers.append(tuple(graph.by_id[mod_id] for mod_id in current_ids))
        visited_count += len(current_ids)

        next_ready: list[str] = []
        for mod_id in current_ids:
            for dep_id in graph.dependents[mod_id]:
                graph.in_degree[dep_id] -= 1
                if graph.in_degree[dep_id] == 0:
                    next_ready.append(dep_id)
        next_ready.sort(key=lambda mod_id: graph.order_index[mod_id])
        ready.extend(next_ready)

    if visited_count != len(adapters):
        stuck = sorted(mod_id for mod_id, deg in graph.in_degree.items() if deg > 0)
        msg = f"Cyclic dependency detected among modifiers: {', '.join(stuck)}"
        raise DagCycleError(msg)

    return tuple(layers)


async def run_modifier_dag[CtxT: PipelineRunContext](
    adapters: Sequence[ModifierAdapter[CtxT]],
    ctx: CtxT,
    *,
    on_modifier_done: Callable[[str, bool], Awaitable[None]] | None = None,
) -> DagExecutionReport:
    """Runs resolved DAG layers sequentially while executing modifiers within each layer concurrently."""
    layers = resolve_dag_layers(adapters)
    succeeded: list[str] = []
    failed: list[str] = []

    async def _run_one(adapter: ModifierAdapter[CtxT]) -> tuple[str, bool]:
        try:
            await adapter.run(ctx)
        except BotCoreError as exc:
            logger.warning("Modifier '{}' failed with domain error: {}", adapter.id, exc)
            if on_modifier_done is not None:
                await on_modifier_done(adapter.id, False)
            return adapter.id, False
        if on_modifier_done is not None:
            await on_modifier_done(adapter.id, True)
        return adapter.id, True

    for layer in layers:
        outcomes = await asyncio.gather(*(_run_one(adapter) for adapter in layer))
        for mod_id, ok in outcomes:
            if ok:
                succeeded.append(mod_id)
            else:
                failed.append(mod_id)

    return DagExecutionReport(
        layer_ids=tuple(tuple(adapter.id for adapter in layer) for layer in layers),
        succeeded_ids=tuple(succeeded),
        failed_ids=tuple(failed),
    )
