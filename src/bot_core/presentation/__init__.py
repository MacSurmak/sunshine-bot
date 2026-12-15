"""Presentation layer root package (aiogram 3.x transport, UI, middlewares, handlers).

Responsibility:
    Groups all Telegram-facing components: typed CallbackData factories, FSM states,
    ScreenManager/Responder, outer middlewares, inline keyboards, and routers.

Invariants:
    - Presentation handlers never contain hardcoded UI strings (strictly via Lexicon).
    - Interactive screens are rendered exclusively via `ScreenManager` / `Responder`.

Dependencies:
    aiogram, bot_core.domain, bot_core.lexicon, bot_core.infrastructure, bot_core.application.

Extension Point:
    Add feature-specific handlers, keyboards, and callbacks under their respective subpackages.
"""
