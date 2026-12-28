"""APScheduler runner exports.

Responsibility:
    Exposes `SchedulerManager` for cron jobs and one-off timers.

Invariants:
    - Always runs with the validated `ZoneInfo` timezone from Settings.

Dependencies:
    bot_core.infrastructure.scheduler.runner.

Extension Point:
    Register business cron jobs in `runner.py` or during `main.py` bootstrap.
"""

from typing import Final

from bot_core.infrastructure.scheduler.runner import SchedulerManager

__all__: Final[tuple[str, ...]] = ("SchedulerManager",)
