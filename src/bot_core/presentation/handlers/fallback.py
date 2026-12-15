"""Catch-all fallback router preserving the bottom-anchored active screen invariant.

Responsibility:
    Intercepts any unhandled text/media message outside active FSM flows, deletes
    the old interactive screen that scrolled up, and re-renders the main menu at
    the bottom of the chat with a polite localized hint.

Invariants:
    - MUST always be registered LAST in `build_root_router()`.

Dependencies:
    aiogram, bot_core.domain.models, bot_core.presentation.keyboards.common_kb,
    bot_core.presentation.messaging.screen_manager.

Extension Point:
    Never add business logic here; register domain routers before this router.
"""

from __future__ import annotations

from typing import Final

from aiogram import Router
from aiogram.types import Message

from bot_core.domain.models import User
from bot_core.presentation.keyboards.common_kb import main_menu_kb
from bot_core.presentation.messaging.screen_manager import Responder

router: Final[Router] = Router(name="fallback")


@router.message()
async def handle_fallback(
    message: Message,
    user: User,
    responder: Responder,
) -> None:
    """Re-anchors the active menu screen at the bottom on unexpected user input."""
    _ = message
    await responder.show_screen(
        responder.l10n.common.fallback_hint,
        reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
        force_new=True,
    )
