"""Domain layer exports: enums, exceptions, and ORM entities.

Responsibility:
    Provides clean imports for core domain primitives independent of transport
    (aiogram) and infrastructure details.

Invariants:
    - Domain layer must NEVER import from presentation or infrastructure.

Dependencies:
    domain.enums, domain.exceptions, domain.models.

Extension Point:
    Re-export new domain models and enums here as business features are added.
"""

from bot_core.domain.enums import AuthMode, UserRole
from bot_core.domain.exceptions import (
    AccessDeniedError,
    BotCoreError,
    LexiconValidationError,
    StartupValidationError,
)
from bot_core.domain.models import Invite, User

__all__ = [
    "AccessDeniedError",
    "AuthMode",
    "BotCoreError",
    "Invite",
    "LexiconValidationError",
    "StartupValidationError",
    "User",
    "UserRole",
]
