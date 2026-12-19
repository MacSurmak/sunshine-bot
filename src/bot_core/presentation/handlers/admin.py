"""Administrator panel handlers: stats, paginated users, search, cards, invites, and media broadcast.

Responsibility:
    Provides a production admin dashboard guarded by `user.is_admin` with:
    - Auth-mode-aware Invites management (create, list active, 1-click revoke;
      visible ONLY when `auth_mode == AuthMode.INVITE_ONLY`).
    - Paginated user list + instant Search (FSM button + `/user <id|@username>`).
    - Per-user management card with universal hard ban (`is_banned`, works in ALL
      auth modes) and access toggle (`is_authorized`, shown outside `open` mode).
    - Two-step confirmed broadcasts supporting any Telegram message (text, photo,
      video, document) via `BroadcastService.run_copy`.

Invariants:
    - Every entry point checks `user.is_admin` explicitly before executing.
    - All screens pass through `responder.show_screen(...)`.

Dependencies:
    html, math, aiogram, sqlalchemy, bot_core.application.broadcast,
    bot_core.config.settings, bot_core.domain.*,
    bot_core.infrastructure.db.repos, bot_core.presentation.*.

Extension Point:
    Add domain-specific admin tools here.
"""

from __future__ import annotations

import html
import math
from typing import Final

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandObject
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.broadcast import BroadcastService
from bot_core.config.settings import Settings
from bot_core.domain.enums import AuthMode
from bot_core.domain.models import User
from bot_core.infrastructure.db.repos.invite_repo import InviteRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.presentation.callbacks import AdminCb, PageCb
from bot_core.presentation.keyboards.admin_kb import (
    ADMIN_USERS_PAGE_SCOPE,
    admin_broadcast_confirm_kb,
    admin_cancel_kb,
    admin_invites_kb,
    admin_panel_kb,
    admin_user_card_kb,
    admin_user_search_results_kb,
    admin_users_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.messaging.timefmt import format_user_dt
from bot_core.presentation.middlewares.auth import INVITE_PAYLOAD_PREFIX
from bot_core.presentation.states import AdminBroadcastState, AdminUserSearchState

router: Final[Router] = Router(name="admin")
_USERS_PAGE_SIZE: Final[int] = 6


async def _render_admin_panel(
    *,
    session: AsyncSession,
    settings: Settings,
    responder: Responder,
    force_new: bool = False,
) -> None:
    """Loads aggregate user stats and renders the admin dashboard screen."""
    repo = UserRepository(session)
    stats = await repo.get_stats()
    text = responder.l10n.admin.panel_title.format(
        active_users=stats.active_users,
        total_users=stats.total_users,
        auth_mode=settings.telegram.auth_mode.value,
    )
    await responder.show_screen(
        text,
        reply_markup=admin_panel_kb(
            responder.l10n,
            auth_mode=settings.telegram.auth_mode,
        ),
        force_new=force_new,
    )


async def _render_users_page(
    *,
    session: AsyncSession,
    settings: Settings,
    responder: Responder,
    page: int,
    notice: str = "",
) -> None:
    """Renders a paginated page of registered users."""
    repo = UserRepository(session)
    users, total = await repo.list_page(page=page, page_size=_USERS_PAGE_SIZE)
    if total == 0:
        await responder.show_screen(
            responder.l10n.admin.users_empty,
            reply_markup=admin_panel_kb(
                responder.l10n,
                auth_mode=settings.telegram.auth_mode,
            ),
        )
        return

    total_pages = max(1, math.ceil(total / _USERS_PAGE_SIZE))
    safe_page = min(max(1, page), total_pages)
    header = responder.l10n.admin.users_title.format(
        page=safe_page,
        total_pages=total_pages,
    )
    body = f"{notice}\n\n{header}" if notice else header
    await responder.show_screen(
        body,
        reply_markup=admin_users_kb(
            responder.l10n,
            users=users,
            page=safe_page,
            total_pages=total_pages,
        ),
    )


async def _render_user_card(
    *,
    target: User,
    admin_user: User,
    settings: Settings,
    responder: Responder,
    page: int,
    notice: str = "",
    force_new: bool = False,
) -> None:
    """Renders the detailed user management card with ban/access controls."""
    l10n = responder.l10n.admin

    last_seen = (
        format_user_dt(target.last_seen_at, user_timezone=admin_user.timezone)
        if target.last_seen_at is not None
        else "—"
    )
    username = f"@{html.escape(target.username)}" if target.username else "—"
    card_text = l10n.user_card.format(
        full_name=html.escape(target.full_name),
        telegram_id=target.telegram_id,
        username=username,
        role=html.escape(target.role),
        active=l10n.status_yes if target.is_active else l10n.status_no,
        authorized=l10n.status_yes if target.is_authorized else l10n.status_no,
        banned=l10n.status_yes if target.is_banned else l10n.status_no,
        timezone=html.escape(target.timezone),
        last_seen=html.escape(last_seen),
    )
    body = f"{notice}\n\n{card_text}" if notice else card_text
    await responder.show_screen(
        body,
        reply_markup=admin_user_card_kb(
            responder.l10n,
            target=target,
            page=page,
            auth_mode=settings.telegram.auth_mode,
        ),
        force_new=force_new,
    )


async def _render_invites_screen(
    *,
    session: AsyncSession,
    responder: Responder,
    notice: str = "",
) -> None:
    """Renders the active invites list with Create and 1-click Revoke buttons."""
    invite_repo = InviteRepository(session)
    invites = await invite_repo.list_active()
    header = (
        responder.l10n.admin.invites_title.format(count=len(invites))
        if invites
        else responder.l10n.admin.invites_empty
    )
    body = f"{notice}\n\n{header}" if notice else header
    await responder.show_screen(
        body,
        reply_markup=admin_invites_kb(responder.l10n, invites=invites),
    )


@router.message(Command("admin"))
async def cmd_admin(
    message: Message,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Opens the admin dashboard if the caller is an administrator."""
    _ = message
    if not user.is_admin:
        await responder.send_to(
            chat_id=user.telegram_id,
            text=responder.l10n.errors.admin_only,
        )
        return
    await state.clear()
    await _render_admin_panel(
        session=session,
        settings=settings,
        responder=responder,
        force_new=True,
    )


@router.message(Command("user"))
async def cmd_find_user(
    message: Message,
    *,
    command: CommandObject,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Quick admin lookup `/user <telegram_id|@username|name>`."""
    _ = message
    if not user.is_admin:
        await responder.send_to(
            chat_id=user.telegram_id,
            text=responder.l10n.errors.admin_only,
        )
        return
    await state.clear()
    query = command.args.strip() if command.args else ""
    if not query:
        await state.set_state(AdminUserSearchState.waiting_query)
        await responder.show_screen(
            responder.l10n.admin.user_search_prompt,
            reply_markup=admin_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    repo = UserRepository(session)
    matches = await repo.search_users(query)
    if not matches:
        await responder.show_screen(
            responder.l10n.admin.user_search_empty.format(query=html.escape(query)),
            reply_markup=admin_user_search_results_kb(responder.l10n, users=[]),
            force_new=True,
        )
        return
    if len(matches) == 1:
        await _render_user_card(
            target=matches[0],
            admin_user=user,
            settings=settings,
            responder=responder,
            page=1,
            force_new=True,
        )
        return
    await responder.show_screen(
        responder.l10n.admin.user_search_results.format(query=html.escape(query)),
        reply_markup=admin_user_search_results_kb(responder.l10n, users=matches),
        force_new=True,
    )


@router.callback_query(AdminCb.filter(F.action == "panel"))
async def cb_admin_panel(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Opens or refreshes the admin dashboard in place."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    await state.clear()
    await _render_admin_panel(session=session, settings=settings, responder=responder)


@router.callback_query(AdminCb.filter(F.action == "users"))
async def cb_admin_users(
    callback: CallbackQuery,
    callback_data: AdminCb,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Displays the first/requested page of users."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    await _render_users_page(
        session=session,
        settings=settings,
        responder=responder,
        page=callback_data.page,
    )


@router.callback_query(PageCb.filter(F.scope == ADMIN_USERS_PAGE_SCOPE))
async def cb_admin_users_page(
    callback: CallbackQuery,
    callback_data: PageCb,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Handles Paginator arrows for the admin users list."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    await _render_users_page(
        session=session,
        settings=settings,
        responder=responder,
        page=callback_data.page,
    )


@router.callback_query(AdminCb.filter(F.action == "search_user"))
async def cb_admin_search_user(
    callback: CallbackQuery,
    *,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Starts the FSM user search prompt."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    await state.set_state(AdminUserSearchState.waiting_query)
    await responder.show_screen(
        responder.l10n.admin.user_search_prompt,
        reply_markup=admin_cancel_kb(responder.l10n),
    )


@router.message(AdminUserSearchState.waiting_query)
async def msg_admin_search_query(
    message: Message,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Processes the admin's user search query and renders match(es)."""
    if not user.is_admin:
        await state.clear()
        return
    query = message.text.strip() if message.text else ""
    if not query:
        await responder.show_screen(
            responder.l10n.admin.user_search_prompt,
            reply_markup=admin_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    await state.clear()
    repo = UserRepository(session)
    matches = await repo.search_users(query)
    if not matches:
        await responder.show_screen(
            responder.l10n.admin.user_search_empty.format(query=html.escape(query)),
            reply_markup=admin_user_search_results_kb(responder.l10n, users=[]),
            force_new=True,
        )
        return
    if len(matches) == 1:
        await _render_user_card(
            target=matches[0],
            admin_user=user,
            settings=settings,
            responder=responder,
            page=1,
            force_new=True,
        )
        return
    await responder.show_screen(
        responder.l10n.admin.user_search_results.format(query=html.escape(query)),
        reply_markup=admin_user_search_results_kb(responder.l10n, users=matches),
        force_new=True,
    )


@router.callback_query(AdminCb.filter(F.action == "user_card"))
async def cb_user_card(
    callback: CallbackQuery,
    callback_data: AdminCb,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Opens the detailed management card for a selected user."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    repo = UserRepository(session)
    target = await repo.get_by_telegram_id(callback_data.target_id)
    if target is None:
        await _render_users_page(
            session=session,
            settings=settings,
            responder=responder,
            page=callback_data.page,
        )
        return
    await _render_user_card(
        target=target,
        admin_user=user,
        settings=settings,
        responder=responder,
        page=callback_data.page,
    )


@router.callback_query(AdminCb.filter(F.action == "toggle_ban"))
async def cb_toggle_ban(
    callback: CallbackQuery,
    callback_data: AdminCb,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Toggles hard ban (`is_banned`) for the target user across all auth modes."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    repo = UserRepository(session)
    target = await repo.get_by_telegram_id(callback_data.target_id)
    if target is None or target.is_admin:
        await _render_users_page(
            session=session,
            settings=settings,
            responder=responder,
            page=callback_data.page,
        )
        return

    new_ban = not target.is_banned
    await repo.set_banned(target.telegram_id, is_banned=new_ban)
    target.is_banned = new_ban
    await session.commit()
    logger.info("Admin {} set is_banned={} for user {}", user.telegram_id, new_ban, target.telegram_id)
    status_label = (
        responder.l10n.admin.status_banned
        if new_ban
        else responder.l10n.admin.status_unbanned
    )
    notice = responder.l10n.admin.user_ban_updated.format(
        target_id=target.telegram_id,
        status=status_label,
    )
    await _render_user_card(
        target=target,
        admin_user=user,
        settings=settings,
        responder=responder,
        page=callback_data.page,
        notice=notice,
    )


@router.callback_query(AdminCb.filter(F.action == "toggle_user"))
async def cb_toggle_user(
    callback: CallbackQuery,
    callback_data: AdminCb,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Toggles `is_authorized` for the selected user and refreshes their card."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    repo = UserRepository(session)
    target = await repo.get_by_telegram_id(callback_data.target_id)
    if target is None or target.is_admin:
        await _render_users_page(
            session=session,
            settings=settings,
            responder=responder,
            page=callback_data.page,
        )
        return

    new_status = not target.is_authorized
    await repo.set_authorized(target.telegram_id, is_authorized=new_status)
    target.is_authorized = new_status
    await session.commit()
    logger.info("Admin {} set is_authorized={} for user {}", user.telegram_id, new_status, target.telegram_id)
    status_label = (
        responder.l10n.admin.status_active
        if new_status
        else responder.l10n.admin.status_blocked
    )
    notice = responder.l10n.admin.user_toggled.format(
        target_id=target.telegram_id,
        status=status_label,
    )
    await _render_user_card(
        target=target,
        admin_user=user,
        settings=settings,
        responder=responder,
        page=callback_data.page,
        notice=notice,
    )


@router.callback_query(AdminCb.filter(F.action == "invites"))
async def cb_admin_invites(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Displays active unused invites when `auth_mode == INVITE_ONLY`."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    if settings.telegram.auth_mode != AuthMode.INVITE_ONLY:
        await _render_admin_panel(session=session, settings=settings, responder=responder)
        return
    await _render_invites_screen(session=session, responder=responder)


@router.callback_query(AdminCb.filter(F.action == "invite"))
async def cb_create_invite(
    callback: CallbackQuery,
    *,
    bot: Bot,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Generates a single-use deep-link invitation URL in `invite_only` mode."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    if settings.telegram.auth_mode != AuthMode.INVITE_ONLY:
        await _render_admin_panel(session=session, settings=settings, responder=responder)
        return

    invite_repo = InviteRepository(session)
    invite = await invite_repo.create(created_by=user.telegram_id)
    await session.commit()
    logger.info("Admin {} created invite #{}", user.telegram_id, invite.id)

    me = await bot.get_me()
    bot_username = me.username if me.username is not None else "bot"
    invite_url = f"https://t.me/{bot_username}?start={INVITE_PAYLOAD_PREFIX}{invite.token}"
    notice = responder.l10n.admin.invite_created.format(invite_url=invite_url)
    await _render_invites_screen(session=session, responder=responder, notice=notice)


@router.callback_query(AdminCb.filter(F.action == "revoke_invite"))
async def cb_revoke_invite(
    callback: CallbackQuery,
    callback_data: AdminCb,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    responder: Responder,
) -> None:
    """Revokes an unused invitation token and refreshes the invite list."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    if settings.telegram.auth_mode != AuthMode.INVITE_ONLY:
        await _render_admin_panel(session=session, settings=settings, responder=responder)
        return

    invite_repo = InviteRepository(session)
    revoked = await invite_repo.revoke(callback_data.target_id)
    await session.commit()
    if revoked:
        logger.info("Admin {} revoked invite #{}", user.telegram_id, callback_data.target_id)
    notice = responder.l10n.admin.invite_revoked if revoked else ""
    await _render_invites_screen(session=session, responder=responder, notice=notice)


@router.callback_query(AdminCb.filter(F.action == "broadcast"))
async def cb_start_broadcast(
    callback: CallbackQuery,
    *,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Starts step 1 of the broadcast FSM (accepts text, photo, video, or document)."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return
    await state.set_state(AdminBroadcastState.waiting_content)
    await responder.show_screen(
        responder.l10n.admin.broadcast_prompt,
        reply_markup=admin_cancel_kb(responder.l10n),
    )


@router.message(AdminBroadcastState.waiting_content)
async def msg_broadcast_content(
    message: Message,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Stores the admin's message coordinates for `copy_message` and requests confirmation."""
    if not user.is_admin:
        await state.clear()
        return

    await state.update_data(
        broadcast_from_chat_id=message.chat.id,
        broadcast_message_id=message.message_id,
    )
    await state.set_state(AdminBroadcastState.confirm)

    repo = UserRepository(session)
    target_ids = await repo.list_active_telegram_ids()
    confirm_text = responder.l10n.admin.broadcast_confirm.format(count=len(target_ids))
    await responder.show_screen(
        confirm_text,
        reply_markup=admin_broadcast_confirm_kb(responder.l10n),
        force_new=True,
    )


@router.callback_query(
    AdminBroadcastState.confirm,
    AdminCb.filter(F.action == "broadcast_confirm"),
)
async def cb_confirm_broadcast(
    callback: CallbackQuery,
    *,
    settings: Settings,
    user: User,
    responder: Responder,
    state: FSMContext,
    broadcast_service: BroadcastService,
) -> None:
    """Executes the confirmed media/text broadcast and renders the delivery report."""
    if not user.is_admin:
        await callback.answer(responder.l10n.errors.admin_only, show_alert=True)
        return

    fsm_data = await state.get_data()
    from_chat_id = fsm_data.get("broadcast_from_chat_id")
    message_id = fsm_data.get("broadcast_message_id")
    await state.clear()

    if not isinstance(from_chat_id, int) or not isinstance(message_id, int):
        await responder.show_screen(
            responder.l10n.common.cancel_done,
            reply_markup=admin_panel_kb(
                responder.l10n,
                auth_mode=settings.telegram.auth_mode,
            ),
        )
        return

    logger.info("Admin {} started broadcast (msg_id={})", user.telegram_id, message_id)
    report = await broadcast_service.run_copy(
        from_chat_id=from_chat_id,
        message_id=message_id,
    )
    logger.info(
        "Broadcast finished: sent={}, blocked={}, failed={}",
        report.sent,
        report.blocked,
        report.failed,
    )
    summary = responder.l10n.admin.broadcast_done.format(
        sent=report.sent,
        blocked=report.blocked,
        failed=report.failed,
    )
    await responder.show_screen(
        summary,
        reply_markup=admin_panel_kb(
            responder.l10n,
            auth_mode=settings.telegram.auth_mode,
        ),
    )
