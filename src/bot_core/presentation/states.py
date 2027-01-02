"""Core and sunshine-bot Finite State Machine (FSM) state groups.

Responsibility:
    Defines strict `StatesGroup` definitions for multi-step interactive flows:
    - `AdminBroadcastState`: media/text broadcast composition and confirmation.
    - `AdminUserSearchState`: searching users by Telegram ID, `@username`, or name.
    - `PlaceAddState`: adding a new DB-backed saved weather/digest location.
    - `NoteAddState`: adding a new admin context note via plain text message.

Invariants:
    - Every FSM flow must be cleanly escapable via `/cancel` or the Cancel button.

Dependencies:
    aiogram.fsm.state.

Extension Point:
    Add feature-specific `StatesGroup` classes here or in dedicated modules per domain.
"""

from __future__ import annotations

from aiogram.fsm.state import State, StatesGroup


class AdminBroadcastState(StatesGroup):
    """Two-step FSM for composing and confirming an admin broadcast."""

    waiting_content = State()
    confirm = State()


class AdminUserSearchState(StatesGroup):
    """Single-step FSM for searching a user in the admin panel."""

    waiting_query = State()


class PlaceAddState(StatesGroup):
    """Unified pin-first FSM for adding a saved place (location -> scale level -> alias)."""

    waiting_location = State()
    choosing_level = State()
    waiting_alias = State()


class NoteAddState(StatesGroup):
    """Single-step FSM for adding an admin context note via inline button."""

    waiting_text = State()


class WordOverrideAddState(StatesGroup):
    """Single-step FSM for adding words (auto-rated 5) into the unified dictionary via chat."""

    waiting_words = State()
