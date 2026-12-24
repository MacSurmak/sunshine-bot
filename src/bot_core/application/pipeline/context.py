"""Shared execution context passed to every ModifierAdapter in a pipeline run.

Responsibility:
    Bundles the run-scoped `ArtifactBus`, `SubagentRunner`, reference local
    datetime, slot identifier, structured anti-repeat `DigestHistory`, DB
    session factory, dry-run flag, and optional progress callback into a single
    immutable runtime context.

Invariants:
    - `PipelineContext` itself contains zero modifier-specific logic.
    - All timestamps are timezone-aware; `local_today` is derived strictly from
      `reference_local_dt.date()`.
    - When `is_dry_run` is True, modifiers MUST NOT mutate persistent state
      (e.g. must peek instead of popping one-shot pinned nicknames).
    - Zero `Any`, zero `object`.

Dependencies:
    collections.abc, dataclasses, datetime, sqlalchemy.ext.asyncio,
    bot_core.application.pipeline.artifacts, bot_core.application.pipeline.bus,
    bot_core.application.pipeline.subagent.

Extension Point:
    Extend `PipelineContext` only with truly cross-cutting run-level services.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.application.pipeline.artifacts import DigestHistory
from bot_core.application.pipeline.bus import ArtifactBus
from bot_core.application.pipeline.subagent import SubagentRunner


@dataclass(frozen=True)
class PipelineContext:
    """Immutable run-scoped execution context shared across all DAG modifiers."""

    slot_id: str
    slot_label: str
    reference_local_dt: datetime
    bus: ArtifactBus
    subagent: SubagentRunner
    history: DigestHistory
    session_factory: async_sessionmaker[AsyncSession]
    on_progress: Callable[[str], Awaitable[None]] | None = None
    on_llm_call: Callable[[], None] | None = None
    is_dry_run: bool = False

    @property
    def local_today(self) -> date:
        """Returns the calendar date in the bot's configured timezone."""
        return self.reference_local_dt.date()

    async def report_progress(self, status: str) -> None:
        """Forwards a live progress line to the admin status tracker if attached."""
        if self.on_progress is not None:
            await self.on_progress(status)
