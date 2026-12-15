"""Domain and startup exception hierarchy.

Responsibility:
    Centralizes typed application exceptions so failure modes are explicit,
    distinguishable, and never masked by generic Exception catches.

Invariants:
    - All custom exceptions inherit from BotCoreError.
    - StartupValidationError signals fatal misconfiguration and aborts boot.

Dependencies:
    Standard library only.

Extension Point:
    Subclass BotCoreError for domain-specific errors (e.g. WeatherCityNotFoundError).
"""

from __future__ import annotations


class BotCoreError(Exception):
    """Base exception for all predictable errors in bot_core."""


class StartupValidationError(BotCoreError):
    """Raised when configuration, secrets, DB, Redis, or locales fail boot validation."""


class LexiconValidationError(StartupValidationError):
    """Raised when locale YAML files miss keys or have mismatched placeholders."""


class AccessDeniedError(BotCoreError):
    """Raised when a user attempts an action outside their role or access policy."""
