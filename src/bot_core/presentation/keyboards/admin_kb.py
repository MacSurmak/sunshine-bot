"""Admin panel inline keyboard builders with auth-mode awareness, search, and user cards.

Responsibility:
    Builds keyboards for the admin dashboard (hiding Invites outside `invite_only`),
    paginated user management list with Search, per-user action cards (ban + access),
    active invite management with 1-click revoke, and two-step broadcast confirmation.

Invariants:
    - Uses `AdminCb`, `MenuCb`, and `build_pagination_row` exclusively.
    - Invites button is rendered ONLY when `auth_mode == AuthMode.INVITE_ONLY`.
    - Access toggle button is rendered ONLY when `auth_mode != AuthMode.OPEN`.

Dependencies:
    typing, aiogram.types, bot_core.domain.enums, bot_core.domain.models,
    bot_core.lexicon.schema, bot_core.presentation.callbacks,
    bot_core.presentation.keyboards.paginator.

Extension Point:
    Add domain admin actions (e.g. "Force Cron Run") to `admin_panel_kb`.
"""

from __future__ import annotations

from typing import Final

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot_core.domain.enums import AuthMode
from bot_core.domain.models import Invite, User
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import AdminCb, MenuCb, SunshineCb
from bot_core.presentation.keyboards.paginator import build_pagination_row

ADMIN_USERS_PAGE_SCOPE: Final[str] = "admin_users"
_TOKEN_PREVIEW_LEN: Final[int] = 10


def _user_status_marker(user: User) -> str:
    """Returns a concise visual marker reflecting ban and authorization state."""
    if user.is_banned:
        return "🚫"
    if user.is_authorized:
        return "✅"
    return "⛔"


def admin_panel_kb(
    l10n: LexiconSchema,
    *,
    auth_mode: AuthMode,
) -> InlineKeyboardMarkup:
    """Builds the main admin dashboard inline keyboard tailored to `auth_mode`."""
    top_row: list[InlineKeyboardButton] = [
        InlineKeyboardButton(
            text=l10n.admin.btn_users,
            callback_data=AdminCb(action="users", page=1).pack(),
        ),
    ]
    if auth_mode == AuthMode.INVITE_ONLY:
        top_row.append(
            InlineKeyboardButton(
                text=l10n.admin.btn_invites,
                callback_data=AdminCb(action="invites").pack(),
            )
        )

    return InlineKeyboardMarkup(
        inline_keyboard=[
            top_row,
            [
                InlineKeyboardButton(
                    text=l10n.admin.btn_broadcast,
                    callback_data=AdminCb(action="broadcast").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.sunshine.btn_test_digest,
                    callback_data=SunshineCb(action="test_digest").pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_back_main,
                    callback_data=MenuCb(action="main").pack(),
                ),
            ],
        ]
    )


def admin_users_kb(
    l10n: LexiconSchema,
    *,
    users: list[User],
    page: int,
    total_pages: int,
) -> InlineKeyboardMarkup:
    """Builds the paginated user list opening user cards, plus a Search button."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=l10n.admin.btn_search_user,
                callback_data=AdminCb(action="search_user").pack(),
            )
        ]
    ]
    for item in users:
        marker = _user_status_marker(item)
        label = f"{marker} {item.full_name} ({item.telegram_id})"
        rows.append(
            [
                InlineKeyboardButton(
                    text=label,
                    callback_data=AdminCb(
                        action="user_card",
                        page=page,
                        target_id=item.telegram_id,
                    ).pack(),
                )
            ]
        )

    nav_row = build_pagination_row(
        scope=ADMIN_USERS_PAGE_SCOPE,
        page=page,
        total_pages=total_pages,
    )
    if nav_row:
        rows.append(nav_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.admin.btn_back_admin,
                callback_data=AdminCb(action="panel").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_user_search_results_kb(
    l10n: LexiconSchema,
    *,
    users: list[User],
) -> InlineKeyboardMarkup:
    """Builds clickable buttons for search matches."""
    rows: list[list[InlineKeyboardButton]] = []
    for item in users:
        marker = _user_status_marker(item)
        label = f"{marker} {item.full_name} ({item.telegram_id})"
        rows.append(
            [
                InlineKeyboardButton(
                    text=label,
                    callback_data=AdminCb(
                        action="user_card",
                        page=1,
                        target_id=item.telegram_id,
                    ).pack(),
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.admin.btn_search_user,
                callback_data=AdminCb(action="search_user").pack(),
            ),
            InlineKeyboardButton(
                text=l10n.admin.btn_back_users,
                callback_data=AdminCb(action="users", page=1).pack(),
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_user_card_kb(
    l10n: LexiconSchema,
    *,
    target: User,
    page: int,
    auth_mode: AuthMode,
) -> InlineKeyboardMarkup:
    """Builds the per-user management card keyboard (universal ban + optional access toggle)."""
    rows: list[list[InlineKeyboardButton]] = []
    if not target.is_admin:
        ban_label = l10n.admin.btn_unban if target.is_banned else l10n.admin.btn_ban
        action_row: list[InlineKeyboardButton] = [
            InlineKeyboardButton(
                text=ban_label,
                callback_data=AdminCb(
                    action="toggle_ban",
                    page=page,
                    target_id=target.telegram_id,
                ).pack(),
            )
        ]
        if auth_mode != AuthMode.OPEN:
            auth_label = (
                l10n.admin.btn_revoke_access
                if target.is_authorized
                else l10n.admin.btn_grant_access
            )
            action_row.append(
                InlineKeyboardButton(
                    text=auth_label,
                    callback_data=AdminCb(
                        action="toggle_user",
                        page=page,
                        target_id=target.telegram_id,
                    ).pack(),
                )
            )
        rows.append(action_row)

    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.admin.btn_back_users,
                callback_data=AdminCb(action="users", page=page).pack(),
            ),
            InlineKeyboardButton(
                text=l10n.admin.btn_back_admin,
                callback_data=AdminCb(action="panel").pack(),
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_invites_kb(
    l10n: LexiconSchema,
    *,
    invites: list[Invite],
) -> InlineKeyboardMarkup:
    """Builds the invite management screen with Create button and 1-click revoke rows."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=l10n.admin.btn_invite,
                callback_data=AdminCb(action="invite").pack(),
            )
        ]
    ]
    for inv in invites:
        preview = inv.token[:_TOKEN_PREVIEW_LEN]
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🗑 #{inv.id} ({preview}...)",
                    callback_data=AdminCb(
                        action="revoke_invite",
                        target_id=inv.id,
                    ).pack(),
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text=l10n.admin.btn_back_admin,
                callback_data=AdminCb(action="panel").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_cancel_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Builds a single Cancel button returning to the admin panel."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.common.btn_cancel,
                    callback_data=MenuCb(action="cancel").pack(),
                )
            ]
        ]
    )


def admin_broadcast_confirm_kb(l10n: LexiconSchema) -> InlineKeyboardMarkup:
    """Builds the Confirm / Cancel keyboard for step 2 of broadcast."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=l10n.admin.btn_confirm_send,
                    callback_data=AdminCb(action="broadcast_confirm").pack(),
                ),
                InlineKeyboardButton(
                    text=l10n.common.btn_cancel,
                    callback_data=MenuCb(action="cancel").pack(),
                ),
            ]
        ]
    )
