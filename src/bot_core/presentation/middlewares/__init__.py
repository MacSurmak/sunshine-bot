"""Middleware pipeline exports.

Responsibility:
    Exposes the ordered outer middleware stack registered on `dp.update`
    (`DbSessionMiddleware`, `UserContextMiddleware`, `AuthMiddleware`,
    `ThrottlingMiddleware`) and `InstantCallbackAckMiddleware` registered on
    `dp.callback_query`.

Invariants:
    - All outer middlewares run before filters and handlers.
    - `InstantCallbackAckMiddleware` answers every authorized callback immediately
      before executing slow async handlers.

Dependencies:
    bot_core.presentation.middlewares.*.

Extension Point:
    Add domain-specific middlewares (e.g. metrics/tracing) in this package.
"""

from typing import Final

from bot_core.presentation.middlewares.auth import AuthMiddleware
from bot_core.presentation.middlewares.callback_ack import InstantCallbackAckMiddleware
from bot_core.presentation.middlewares.db import DbSessionMiddleware
from bot_core.presentation.middlewares.throttling import ThrottlingMiddleware
from bot_core.presentation.middlewares.user_context import UserContextMiddleware

__all__: Final[tuple[str, ...]] = (
    "AuthMiddleware",
    "DbSessionMiddleware",
    "InstantCallbackAckMiddleware",
    "ThrottlingMiddleware",
    "UserContextMiddleware",
)
