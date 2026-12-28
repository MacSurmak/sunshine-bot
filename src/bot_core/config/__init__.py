"""Configuration package exports.

Responsibility:
    Exposes validated Settings models and the explicit `load_settings` entrypoint.

Invariants:
    - Importing this package performs zero filesystem or environment I/O.

Dependencies:
    bot_core.config.settings.

Extension Point:
    Export additional domain config sections here when extending Settings.
"""

from typing import Final

from bot_core.config.settings import (
    AppSettings,
    DatabaseSettings,
    HealthSettings,
    RedisSettings,
    SchedulerSettings,
    SecretsSettings,
    Settings,
    TelegramSettings,
    ThrottlingSettings,
    WebhookSettings,
    load_settings,
)

__all__: Final[tuple[str, ...]] = (
    "AppSettings",
    "DatabaseSettings",
    "HealthSettings",
    "RedisSettings",
    "SchedulerSettings",
    "SecretsSettings",
    "Settings",
    "TelegramSettings",
    "ThrottlingSettings",
    "WebhookSettings",
    "load_settings",
)
