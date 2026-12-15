"""Router assembly enforcing strict registration order.

Responsibility:
    Assembles the root presentation router with deterministic precedence:
    1. `errors_router` (global exception catcher)
    2. `chat_member_router` (`my_chat_member` block/unblock tracking)
    3. `common_router` (`/start`, `/help`, `/lang`, `/cancel`, main menu)
    4. `admin_router` (`/admin`, users, invites, broadcast)
    5. Business routers (extension point inserted BEFORE `fallback_router`)
    6. `fallback_router` (ALWAYS last: catches unhandled input and keeps active screen at bottom)

Invariants:
    - `fallback_router` MUST always be registered last.

Dependencies:
    aiogram, bot_core.presentation.handlers.*.

Extension Point:
    Pass feature routers via `extra_routers` in `build_root_router(extra_routers=...)`.
"""

from __future__ import annotations

from collections.abc import Sequence

from aiogram import Router

from bot_core.presentation.handlers.admin import router as admin_router
from bot_core.presentation.handlers.chat_member import router as chat_member_router
from bot_core.presentation.handlers.common import router as common_router
from bot_core.presentation.handlers.errors import router as errors_router
from bot_core.presentation.handlers.fallback import router as fallback_router


def build_root_router(*, extra_routers: Sequence[Router] = ()) -> Router:
    """Assembles all core and optional business routers in strict precedence order."""
    root = Router(name="root")
    root.include_router(errors_router)
    root.include_router(chat_member_router)
    root.include_router(common_router)
    root.include_router(admin_router)
    for feature_router in extra_routers:
        root.include_router(feature_router)
    root.include_router(fallback_router)
    return root
