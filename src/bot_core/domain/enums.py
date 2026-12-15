"""Core domain enumerations for roles and access control modes.

Responsibility:
    Defines canonical StrEnum types shared across configuration, persistence,
    and presentation authorization logic.

Invariants:
    - All enum values are lowercase snake_case strings for stable DB/YAML serialization.

Dependencies:
    Standard library enum.StrEnum.

Extension Point:
    Add project-specific roles or domain status enums alongside these base types.
"""

from __future__ import annotations

from enum import StrEnum


class UserRole(StrEnum):
    """Authorization role assigned to a Telegram user."""

    USER = "user"
    ADMIN = "admin"


class AuthMode(StrEnum):
    """Bot-wide access control policy enforced by AuthMiddleware."""

    OPEN = "open"
    WHITELIST = "whitelist"
    INVITE_ONLY = "invite_only"
