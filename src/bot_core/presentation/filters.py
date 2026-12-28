"""Reusable aiogram filters for centralized access control.

Responsibility:
    Provides single-source-of-truth router/handler filters (such as `IsAdminFilter`)
    so authorization checks are never duplicated across individual handlers.

Invariants:
    - Filters are pure, stateless predicates with zero side effects.
    - Relies on `user: User` injected by `UserContextMiddleware`.

Dependencies:
    aiogram.filters, aiogram.types, bot_core.domain.models.

Extension Point:
    Add reusable role or feature-flag `BaseFilter` subclasses here and attach them
    at router or handler level.
"""

from __future__ import annotations

from aiogram.filters import BaseFilter
from aiogram.types import TelegramObject

from bot_core.domain.models import User


class IsAdminFilter(BaseFilter):
    """Allows updates only when the injected `User` has administrator privileges."""

    async def __call__(
        self,
        event: TelegramObject,
        *,
        user: User | None = None,
    ) -> bool:
        """Returns `True` if `user` is present and `user.is_admin` is `True`."""
        _ = event
        return user is not None and user.is_admin
