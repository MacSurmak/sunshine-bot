"""Messaging primitives: ScreenManager, Responder, HTML-safe splitter, and UTC time formatter.

Responsibility:
    Exposes the single canonical messaging gateway enforcing the single-active-screen
    UI invariant, Telegram API resilience, and user-timezone display formatting.

Invariants:
    - All interactive bot screens must be rendered through `ScreenManager` / `Responder`.

Dependencies:
    bot_core.presentation.messaging.screen_manager, splitter, timefmt.

Extension Point:
    Extend `ScreenManager` with media screen helpers (`show_photo_screen`) as needed.
"""

from typing import Final

from bot_core.presentation.messaging.screen_manager import Responder, ScreenManager
from bot_core.presentation.messaging.splitter import split_html_text
from bot_core.presentation.messaging.timefmt import format_user_dt

__all__: Final[tuple[str, ...]] = ("Responder", "ScreenManager", "format_user_dt", "split_html_text")
