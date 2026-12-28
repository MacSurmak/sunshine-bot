"""Timezone-aware APScheduler wrapper supporting embedded or standalone execution.

Responsibility:
    Manages `AsyncIOScheduler` lifecycle (start/shutdown) bound to the application's
    configured `ZoneInfo` timezone, providing a clean extension hook for periodic
    cron jobs and scheduled one-off timers.

Invariants:
    - Never uses naive local machine time; timezone is injected explicitly from Settings.
    - When `scheduler.standalone_mode` is true, `main.py` skips starting the embedded
      scheduler so a dedicated `scheduler_entry.py` worker can run without duplicate jobs.

Dependencies:
    apscheduler.schedulers.asyncio, loguru, zoneinfo.

Extension Point:
    Call `scheduler_manager.add_cron_job(...)` during startup to attach domain jobs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Protocol, cast
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from loguru import logger


class _ScheduledJob(Protocol):
    """Minimal structural type for untyped APScheduler Job objects."""

    id: str


class SchedulerManager:
    """Lifecycle wrapper around APScheduler's AsyncIOScheduler."""

    def __init__(self, timezone: ZoneInfo) -> None:
        """Initializes an AsyncIOScheduler bound to `timezone`."""
        self._scheduler = AsyncIOScheduler(timezone=timezone)
        self._started = False

    @property
    def scheduler(self) -> AsyncIOScheduler:
        """Exposes the underlying AsyncIOScheduler for job registration."""
        return self._scheduler

    def add_cron_job(
        self,
        func: Callable[[], Awaitable[None]],
        *,
        job_id: str,
        hour: str,
        minute: str,
    ) -> None:
        """Registers an idempotent async cron job with coalesce and single-instance guards."""
        self._scheduler.add_job(
            func,
            trigger="cron",
            id=job_id,
            hour=hour,
            minute=minute,
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )

    def add_date_job(
        self,
        func: Callable[[], Awaitable[None]],
        *,
        job_id: str,
        run_date: datetime,
    ) -> None:
        """Registers an idempotent one-off async job scheduled at an exact timezone-aware time."""
        self._scheduler.add_job(
            func,
            trigger="date",
            id=job_id,
            run_date=run_date,
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )

    def remove_jobs_with_prefix(self, prefix: str) -> int:
        """Removes all scheduled jobs whose ID starts with `prefix`."""
        removed = 0
        jobs = cast(list[_ScheduledJob], self._scheduler.get_jobs())
        for job in jobs:
            if job.id.startswith(prefix):
                self._scheduler.remove_job(job.id)
                removed += 1
        return removed

    def start(self) -> None:
        """Starts the scheduler if not already running."""
        if not self._started:
            self._scheduler.start()
            self._started = True
            logger.info("APScheduler started")

    def shutdown(self) -> None:
        """Stops the scheduler cleanly during application shutdown."""
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False
            logger.info("APScheduler stopped")
