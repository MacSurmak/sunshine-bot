"""Sunshine-bot presentation handlers package.

Responsibility:
    Registers all sunshine-bot user and admin handler modules on the shared
    `router` and `admin_router` and re-exports the public handler surface.

Invariants:
    - Importing this package registers every sunshine callback/message handler.
    - All admin-only handlers remain guarded by `IsAdminFilter()` on `admin_router`.

Dependencies:
    bot_core.presentation.handlers.sunshine.*.

Extension Point:
    Add a new feature handler module and import it here to register its routes.
"""

from __future__ import annotations

from bot_core.presentation.handlers.sunshine.chat import msg_chat_agent
from bot_core.presentation.handlers.sunshine.common import admin_router, router
from bot_core.presentation.handlers.sunshine.daily_plan import (
    cb_daily_plan,
    cb_daily_plan_reroll,
)
from bot_core.presentation.handlers.sunshine.notes import (
    cb_note_add,
    cb_note_done,
    cb_notes_open,
    cb_notes_page,
    msg_note_add_input,
)
from bot_core.presentation.handlers.sunshine.places import (
    cb_place_add,
    cb_place_confirm_alias,
    cb_place_delete,
    cb_place_pick_level,
    cb_place_set_current,
    cb_places_manage,
    cb_places_page,
    msg_place_add_location,
    msg_place_add_non_location,
    msg_place_custom_alias,
)
from bot_core.presentation.handlers.sunshine.reactions import (
    cb_digest_reaction,
    cb_noop,
)
from bot_core.presentation.handlers.sunshine.test_builder import (
    cb_test_builder_random,
    cb_test_builder_run,
    cb_test_builder_toggle,
    cb_test_digest_builder,
    run_admin_test_digest,
)
from bot_core.presentation.handlers.sunshine.weather import (
    cb_weather_menu,
    cb_weather_pick,
    cb_weather_place,
    msg_free_location_weather,
)
from bot_core.presentation.handlers.sunshine.word_overrides import (
    cb_word_override_add,
    cb_word_override_delete,
    cb_word_overrides,
    cb_word_overrides_page,
    msg_word_override_add,
)

__all__ = [
    "admin_router",
    "cb_daily_plan",
    "cb_daily_plan_reroll",
    "cb_digest_reaction",
    "cb_noop",
    "cb_note_add",
    "cb_note_done",
    "cb_notes_open",
    "cb_notes_page",
    "cb_place_add",
    "cb_place_confirm_alias",
    "cb_place_delete",
    "cb_place_pick_level",
    "cb_place_set_current",
    "cb_places_manage",
    "cb_places_page",
    "cb_test_builder_random",
    "cb_test_builder_run",
    "cb_test_builder_toggle",
    "cb_test_digest_builder",
    "cb_weather_menu",
    "cb_weather_pick",
    "cb_weather_place",
    "cb_word_override_add",
    "cb_word_override_delete",
    "cb_word_overrides",
    "cb_word_overrides_page",
    "msg_chat_agent",
    "msg_free_location_weather",
    "msg_note_add_input",
    "msg_place_add_location",
    "msg_place_add_non_location",
    "msg_place_custom_alias",
    "msg_word_override_add",
    "router",
    "run_admin_test_digest",
]
