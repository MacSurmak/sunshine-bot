"""Pydantic v2 schema defining every UI string key across all supported languages.

Responsibility:
    Serves as the typed Single Source of Truth (SSOT) for the presentation layer:
    every user-facing text, button label, and command description must be declared
    as a field on one of these frozen models.

Invariants:
    - `extra="forbid"` rejects undeclared or misspelled YAML keys at boot time.
    - All fields are non-empty strings.

Dependencies:
    pydantic.

Extension Point:
    Add a new frozen section model (e.g. `CartographyLexicon`) and attach it to
    `LexiconSchema`, then add `locales/{lang}/cartography.yaml` for each language.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _LexiconSection(BaseModel):
    """Base frozen section rejecting extra keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class CommonLexicon(_LexiconSection):
    """Core user-facing commands, menus, timezone selector, and navigation buttons."""

    cmd_start_desc: str = Field(min_length=1)
    cmd_help_desc: str = Field(min_length=1)
    cmd_lang_desc: str = Field(min_length=1)
    cmd_cancel_desc: str = Field(min_length=1)
    cmd_admin_desc: str = Field(min_length=1)

    main_menu_title: str = Field(min_length=1)
    invite_activated: str = Field(min_length=1)
    invite_invalid: str = Field(min_length=1)
    help_text: str = Field(min_length=1)
    lang_choose: str = Field(min_length=1)
    lang_updated: str = Field(min_length=1)
    cancel_done: str = Field(min_length=1)
    cancel_nothing: str = Field(min_length=1)
    fallback_hint: str = Field(min_length=1)

    btn_help: str = Field(min_length=1)
    btn_lang: str = Field(min_length=1)
    btn_admin: str = Field(min_length=1)
    btn_back_main: str = Field(min_length=1)
    btn_cancel: str = Field(min_length=1)
    btn_lang_ru: str = Field(min_length=1)
    btn_lang_en: str = Field(min_length=1)


class AdminLexicon(_LexiconSection):
    """Administrator panel texts, user management, search, invites, broadcast, and alerts."""

    panel_title: str = Field(min_length=1)
    users_title: str = Field(min_length=1)
    users_empty: str = Field(min_length=1)
    user_search_prompt: str = Field(min_length=1)
    user_search_empty: str = Field(min_length=1)
    user_search_results: str = Field(min_length=1)
    user_card: str = Field(min_length=1)
    user_toggled: str = Field(min_length=1)
    user_ban_updated: str = Field(min_length=1)
    invites_title: str = Field(min_length=1)
    invites_empty: str = Field(min_length=1)
    invite_created: str = Field(min_length=1)
    invite_revoked: str = Field(min_length=1)
    broadcast_prompt: str = Field(min_length=1)
    broadcast_confirm: str = Field(min_length=1)
    broadcast_done: str = Field(min_length=1)
    alert_error_title: str = Field(min_length=1)

    btn_users: str = Field(min_length=1)
    btn_invites: str = Field(min_length=1)
    btn_invite: str = Field(min_length=1)
    btn_broadcast: str = Field(min_length=1)
    btn_search_user: str = Field(min_length=1)
    btn_ban: str = Field(min_length=1)
    btn_unban: str = Field(min_length=1)
    btn_grant_access: str = Field(min_length=1)
    btn_revoke_access: str = Field(min_length=1)
    btn_back_users: str = Field(min_length=1)
    btn_confirm_send: str = Field(min_length=1)
    btn_back_admin: str = Field(min_length=1)
    status_active: str = Field(min_length=1)
    status_blocked: str = Field(min_length=1)
    status_banned: str = Field(min_length=1)
    status_unbanned: str = Field(min_length=1)
    status_yes: str = Field(min_length=1)
    status_no: str = Field(min_length=1)


class ErrorsLexicon(_LexiconSection):
    """Access control, ban, rate-limit, and unexpected error messages."""

    access_denied: str = Field(min_length=1)
    access_denied_alert: str = Field(min_length=1)
    user_banned: str = Field(min_length=1)
    user_banned_alert: str = Field(min_length=1)
    admin_only: str = Field(min_length=1)
    throttling_warning: str = Field(min_length=1)
    callback_locked: str = Field(min_length=1)
    unexpected_error: str = Field(min_length=1)


class SunshineLexicon(_LexiconSection):
    """Sunshine-bot weather, morning digests, reactions, collection, support, and notes."""

    cmd_weather_desc: str = Field(min_length=1)
    cmd_collection_desc: str = Field(min_length=1)
    cmd_note_desc: str = Field(min_length=1)
    cmd_notes_desc: str = Field(min_length=1)
    cmd_test_digest_desc: str = Field(min_length=1)

    btn_weather: str = Field(min_length=1)
    btn_collection: str = Field(min_length=1)
    btn_back_weather: str = Field(min_length=1)
    btn_react_heart: str = Field(min_length=1)
    btn_react_laugh: str = Field(min_length=1)
    btn_react_dislike: str = Field(min_length=1)
    btn_note_done: str = Field(min_length=1)
    btn_test_digest: str = Field(min_length=1)
    btn_test_digest_next: str = Field(min_length=1)
    btn_test_builder_run: str = Field(min_length=1)
    btn_test_builder_random: str = Field(min_length=1)
    btn_manage_places: str = Field(min_length=1)
    btn_places: str = Field(min_length=1)
    btn_place_add: str = Field(min_length=1)
    btn_notes: str = Field(min_length=1)
    btn_note_add: str = Field(min_length=1)

    weather_menu_title: str = Field(min_length=1)
    weather_card: str = Field(min_length=1)
    weather_daylight_line: str = Field(min_length=1)
    weather_wind_calm: str = Field(min_length=1)
    weather_wind_breezy: str = Field(min_length=1)
    weather_wind_strong: str = Field(min_length=1)
    weather_wind_storm: str = Field(min_length=1)
    weather_not_found: str = Field(min_length=1)
    weather_error: str = Field(min_length=1)
    weather_pick_city: str = Field(min_length=1)

    places_title: str = Field(min_length=1)
    places_add_prompt: str = Field(min_length=1)
    place_added: str = Field(min_length=1)
    place_current_set: str = Field(min_length=1)
    place_deleted: str = Field(min_length=1)
    place_not_found: str = Field(min_length=1)
    places_need_location: str = Field(min_length=1)
    places_choose_level: str = Field(min_length=1)
    places_alias_prompt: str = Field(min_length=1)
    btn_place_confirm: str = Field(min_length=1)

    reaction_saved_heart: str = Field(min_length=1)
    reaction_saved_laugh: str = Field(min_length=1)
    reaction_saved_dislike: str = Field(min_length=1)
    reaction_missing: str = Field(min_length=1)

    collection_title: str = Field(min_length=1)
    collection_empty: str = Field(min_length=1)
    collection_item: str = Field(min_length=1)

    note_usage: str = Field(min_length=1)
    note_add_prompt: str = Field(min_length=1)
    note_saved: str = Field(min_length=1)
    note_when_none: str = Field(min_length=1)
    notes_title: str = Field(min_length=1)
    notes_empty: str = Field(min_length=1)
    notes_item: str = Field(min_length=1)
    note_marked_done: str = Field(min_length=1)
    note_not_found: str = Field(min_length=1)

    test_digest_generating: str = Field(min_length=1)
    test_builder_title: str = Field(min_length=1)
    test_builder_empty_error: str = Field(min_length=1)
    test_digest_sent: str = Field(min_length=1)
    test_digest_failed: str = Field(min_length=1)
    admin_trace_header: str = Field(min_length=1)
    progress_line: str = Field(min_length=1)
    progress_weather: str = Field(min_length=1)
    progress_weather_cities: str = Field(min_length=1)
    progress_weather_ready: str = Field(min_length=1)
    progress_modifiers_loading: str = Field(min_length=1)
    progress_modifiers_ready: str = Field(min_length=1)
    progress_agent_step: str = Field(min_length=1)
    progress_agent_nudge: str = Field(min_length=1)
    progress_agent_nicknames: str = Field(min_length=1)
    progress_agent_search: str = Field(min_length=1)
    progress_agent_search_done: str = Field(min_length=1)
    progress_agent_fix: str = Field(min_length=1)
    progress_agent_fix_detail: str = Field(min_length=1)
    progress_digest_ready: str = Field(min_length=1)
    progress_llm_retry: str = Field(min_length=1)
    progress_llm_failed: str = Field(min_length=1)
    progress_pass_retry: str = Field(min_length=1)


class LexiconSchema(_LexiconSection):
    """Complete typed UI string bundle for a single language."""

    common: CommonLexicon
    admin: AdminLexicon
    errors: ErrorsLexicon
    sunshine: SunshineLexicon
