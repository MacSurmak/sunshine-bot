"""Outer middleware pipeline exports.

Responsibility:
    Exposes the ordered middleware stack registered on `dp.update`:
    1. `DbSessionMiddleware`
    2. `UserContextMiddleware`
    3. `AuthMiddleware`
    4. `ThrottlingMiddleware`

Invariants:
    - All four middlewares are registered as `outer_middleware` so filters and
      handlers always receive `session`, `user`, `lang`, and `responder`.

Dependencies:
    bot_core.presentation.middlewares.*.

Extension Point:
    Add domain-specific middlewares (e.g. metrics/tracing) in this package.
"""

from bot_core.presentation.middlewares.auth import AuthMiddleware
from bot_core.presentation.middlewares.db import DbSessionMiddleware
from bot_core.presentation.middlewares.throttling import ThrottlingMiddleware
from bot_core.presentation.middlewares.user_context import UserContextMiddleware

__all__ = [
    "AuthMiddleware",
    "DbSessionMiddleware",
    "ThrottlingMiddleware",
    "UserContextMiddleware",
]
