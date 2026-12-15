"""Application service layer exports.

Responsibility:
    Holds cross-cutting use cases that coordinate infrastructure and Telegram I/O
    without coupling directly to aiogram routers.

Invariants:
    - Application services receive explicit dependencies via constructor injection.

Dependencies:
    bot_core.application.broadcast.

Extension Point:
    Add domain use-case services here (e.g. `MorningDigestService`, `WeatherService`).
"""

from bot_core.application.broadcast import BroadcastReport, BroadcastService

__all__ = ["BroadcastReport", "BroadcastService"]
