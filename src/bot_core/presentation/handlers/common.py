"""Core user commands and navigation handlers (`/start`, `/help`, `/lang`, `/cancel`).

Responsibility:
    Implements the universal MVP user surface:
    - `/start` with deep-link invite redemption (`/start inv_<token>`)
    - `/help` and main menu navigation
    - `/lang` interactive language switch with instant screen re-render
    - `/cancel` safe FSM reset from any state back to the main menu

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)` to uphold the
      single-active-bottom-screen invariant.

Dependencies:
    html, aiogram, sqlalchemy, bot_core.domain.models,
    bot_core.infrastructure.db.repos, bot_core.presentation.*.

Extension Point:
    Keep core navigation clean; place feature handlers in dedicated router modules.
"""

from __future__ import annotations

import html
from typing import Final

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.models import User
from bot_core.infrastructure.db.repos.invite_repo import InviteRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.callbacks import LangCb, MenuCb
from bot_core.presentation.keyboards.commands import sync_user_commands
from bot_core.presentation.keyboards.common_kb import (
    back_to_main_kb,
    language_kb,
    main_menu_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.middlewares.auth import INVITE_PAYLOAD_PREFIX

router: Final[Router] = Router(name="common")


@router.message(CommandStart(deep_link=True))
async def cmd_start_deep_link(
    message: Message,
    *,
    bot: Bot,
    lexicon: LexiconRegistry,
    command: CommandObject,
    session: AsyncSession,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Handles `/start <payload>` including single-use invite redemption."""
    _ = message
    await state.clear()
    payload = command.args if command.args is not None else ""
    safe_name = html.escape(user.full_name)

    if payload.startswith(INVITE_PAYLOAD_PREFIX):
        token = payload[len(INVITE_PAYLOAD_PREFIX) :]
        invite_repo = InviteRepository(session)
        redeemed = await invite_repo.redeem(token=token, user_id=user.id)
        if not redeemed and not user.is_authorized:
            await responder.show_screen(
                responder.l10n.common.invite_invalid,
                force_new=True,
            )
            return
        if redeemed:
            user_repo = UserRepository(session)
            await user_repo.set_authorized(user.telegram_id, is_authorized=True)
            user.is_authorized = True
            await session.commit()
            logger.info("Invite redeemed: telegram_id={}", user.telegram_id)
            await sync_user_commands(bot, lexicon, chat_id=user.telegram_id, lang=user.lang, is_admin=user.is_admin)
            await responder.show_screen(
                responder.l10n.common.invite_activated.format(name=safe_name),
                reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
                force_new=True,
            )
            return

    await responder.show_screen(
        responder.l10n.common.main_menu_title.format(name=safe_name),
        reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
        force_new=True,
    )


@router.message(CommandStart())
async def cmd_start(
    message: Message,
    *,
    bot: Bot,
    lexicon: LexiconRegistry,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Clears any active FSM state, syncs per-chat command menu, and renders main menu."""
    _ = message
    await state.clear()
    await sync_user_commands(bot, lexicon, chat_id=user.telegram_id, lang=user.lang, is_admin=user.is_admin)
    safe_name = html.escape(user.full_name)
    await responder.show_screen(
        responder.l10n.common.main_menu_title.format(name=safe_name),
        reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
        force_new=True,
    )


@router.message(Command("help"))
async def cmd_help(message: Message, responder: Responder) -> None:
    """Renders the localized help screen at the bottom."""
    _ = message
    await responder.show_screen(
        responder.l10n.common.help_text,
        reply_markup=back_to_main_kb(responder.l10n),
        force_new=True,
    )


@router.message(Command("lang"))
async def cmd_lang(message: Message, responder: Responder) -> None:
    """Renders the language selection screen at the bottom."""
    _ = message
    await responder.show_screen(
        responder.l10n.common.lang_choose,
        reply_markup=language_kb(responder.l10n),
        force_new=True,
    )


@router.message(Command("cancel"))
async def cmd_cancel(
    message: Message,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Cancels any ongoing FSM flow and returns to the main menu."""
    _ = message
    current_state = await state.get_state()
    await state.clear()
    header = (
        responder.l10n.common.cancel_done
        if current_state is not None
        else responder.l10n.common.cancel_nothing
    )
    await responder.show_screen(
        header,
        reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
        force_new=True,
    )


@router.callback_query(MenuCb.filter(F.action == "main"))
async def cb_main_menu(
    callback: CallbackQuery,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Returns to the main menu screen in place."""
    _ = callback
    await state.clear()
    safe_name = html.escape(user.full_name)
    await responder.show_screen(
        responder.l10n.common.main_menu_title.format(name=safe_name),
        reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
    )


@router.callback_query(MenuCb.filter(F.action == "help"))
async def cb_help(callback: CallbackQuery, responder: Responder) -> None:
    """Displays the help screen in place."""
    _ = callback
    await responder.show_screen(
        responder.l10n.common.help_text,
        reply_markup=back_to_main_kb(responder.l10n),
    )


@router.callback_query(MenuCb.filter(F.action == "lang"))
async def cb_lang_menu(callback: CallbackQuery, responder: Responder) -> None:
    """Displays the language selection keyboard in place."""
    _ = callback
    await responder.show_screen(
        responder.l10n.common.lang_choose,
        reply_markup=language_kb(responder.l10n),
    )


@router.callback_query(MenuCb.filter(F.action == "cancel"))
async def cb_cancel(
    callback: CallbackQuery,
    user: User,
    responder: Responder,
    state: FSMContext,
) -> None:
    """Cancels an active FSM flow via inline button and returns to main menu."""
    _ = callback
    await state.clear()
    await responder.show_screen(
        responder.l10n.common.cancel_done,
        reply_markup=main_menu_kb(responder.l10n, is_admin=user.is_admin),
    )


@router.callback_query(LangCb.filter())
async def cb_select_language(
    callback: CallbackQuery,
    callback_data: LangCb,
    *,
    bot: Bot,
    lexicon: LexiconRegistry,
    session: AsyncSession,
    user: User,
    responder: Responder,
) -> None:
    """Persists the selected language and immediately re-renders the main menu."""
    _ = callback
    repo = UserRepository(session)
    await repo.set_language(user.telegram_id, callback_data.code)
    user.lang = callback_data.code
    await session.commit()
    logger.info("Language changed: telegram_id={}, lang={}", user.telegram_id, callback_data.code)

    await sync_user_commands(bot, lexicon, chat_id=user.telegram_id, lang=callback_data.code, is_admin=user.is_admin)
    new_l10n = responder.l10n_for(callback_data.code)
    safe_name = html.escape(user.full_name)
    text = f"{new_l10n.common.lang_updated}\n\n{new_l10n.common.main_menu_title.format(name=safe_name)}"
    await responder.show_screen(
        text,
        reply_markup=main_menu_kb(new_l10n, is_admin=user.is_admin),
    )
