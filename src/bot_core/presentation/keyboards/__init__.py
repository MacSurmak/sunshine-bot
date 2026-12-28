"""Keyboard builders and bot command menu exports.

Responsibility:
    Centralizes all inline keyboard builders, generic pagination controls, and
    Telegram BotCommand menu registration.

Invariants:
    - All button captions come strictly from `LexiconSchema` (zero raw strings).
    - All callbacks use typed `CallbackData` subclasses.

Dependencies:
    bot_core.presentation.keyboards.*.

Extension Point:
    Add feature-specific keyboard modules alongside `common_kb` and `admin_kb`.
"""

from typing import Final

from bot_core.presentation.keyboards.admin_kb import (
    admin_broadcast_confirm_kb,
    admin_cancel_kb,
    admin_panel_kb,
    admin_users_kb,
)
from bot_core.presentation.keyboards.commands import set_bot_commands, sync_user_commands
from bot_core.presentation.keyboards.common_kb import (
    back_to_main_kb,
    language_kb,
    main_menu_kb,
)
from bot_core.presentation.keyboards.paginator import build_pagination_row

__all__: Final[tuple[str, ...]] = (
    "admin_broadcast_confirm_kb",
    "admin_cancel_kb",
    "admin_panel_kb",
    "admin_users_kb",
    "back_to_main_kb",
    "build_pagination_row",
    "language_kb",
    "main_menu_kb",
    "set_bot_commands",
    "sync_user_commands",
)
