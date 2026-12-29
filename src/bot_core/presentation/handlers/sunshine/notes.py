"""Admin context notes list, add FSM, and completion handlers.

Responsibility:
    Presentation handlers for sunshine-bot `notes` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `notes` handlers to this module.
"""


from __future__ import annotations

import html
from typing import Final

from aiogram import F
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.note_service import NoteService
from bot_core.domain.models import User
from bot_core.infrastructure.clients.llm import LlmClientError
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.presentation.callbacks import (
    PageCb,
    SunshineCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    admin_router,
    format_note_when,
    typing_while_busy,
)
from bot_core.presentation.keyboards.paginator import (
    paginate_sequence,
)
from bot_core.presentation.keyboards.sunshine_kb import (
    NOTES_PAGE_SCOPE,
    note_saved_kb,
    notes_kb,
    place_cancel_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.states import NoteAddState

_NOTES_PAGE_SIZE: Final[int] = 5

async def _render_notes_list(
    *,
    session: AsyncSession,
    responder: Responder,
    page: int = 1,
    force_new: bool = False,
    banner: str | None = None,
) -> None:
    """Renders paginated active admin context notes with one-row completion buttons."""
    repo = SunshineRepository(session)
    notes = await repo.list_all_active_notes(limit=100)
    if not notes:
        body = responder.l10n.sunshine.notes_empty
        text = f"{banner}\n\n{body}" if banner else body
        await responder.show_screen(
            text,
            reply_markup=notes_kb(responder.l10n, []),
            force_new=force_new,
        )
        return

    page_slice = paginate_sequence(notes, page=page, page_size=_NOTES_PAGE_SIZE)
    header = responder.l10n.sunshine.notes_title.format(count=page_slice.total_items)
    parts: list[str] = [f"{banner}\n\n{header}" if banner else header]
    for note in page_slice.items:
        parts.append(
            responder.l10n.sunshine.notes_item.format(
                id=note.id,
                when=html.escape(format_note_when(responder.l10n, note)),
                summary=html.escape(note.summary),
            )
        )
    await responder.show_screen(
        "\n\n".join(parts),
        reply_markup=notes_kb(
            responder.l10n,
            page_slice.items,
            page=page_slice.page,
            total_pages=page_slice.total_pages,
        ),
        force_new=force_new,
    )

@admin_router.callback_query(SunshineCb.filter(F.action == "notes"))
async def cb_notes_open(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Admin callback opening the active context notes screen in place."""
    _ = callback

    await _render_notes_list(session=session, responder=responder, page=1)


@admin_router.callback_query(PageCb.filter(F.scope == NOTES_PAGE_SCOPE))
async def cb_notes_page(
    callback: CallbackQuery,
    callback_data: PageCb,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Navigates between pages of active admin context notes."""
    _ = callback
    await _render_notes_list(session=session, responder=responder, page=callback_data.page)


@admin_router.callback_query(SunshineCb.filter(F.action == "note_add"))
async def cb_note_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    responder: Responder,
) -> None:
    """Admin callback starting the button-driven FSM to add a context note."""
    _ = callback

    await state.set_state(NoteAddState.waiting_text)
    await responder.show_screen(
        responder.l10n.sunshine.note_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@admin_router.message(NoteAddState.waiting_text, F.text)
async def msg_note_add_input(
    message: Message,
    state: FSMContext,
    *,
    session: AsyncSession,
    user: User,
    note_service: NoteService,
    responder: Responder,
) -> None:
    """Parses and persists a plain-text admin context note from `NoteAddState`."""
    raw_text = message.text.strip() if message.text else ""
    if not raw_text:
        await responder.show_screen(
            responder.l10n.sunshine.note_add_prompt,
            reply_markup=place_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    try:
        async with typing_while_busy(message):
            note = await note_service.create_note_from_text(
                session=session,
                author_telegram_id=user.telegram_id,
                raw_text=raw_text,
            )
    except LlmClientError as exc:
        logger.warning("Note parsing failed in NoteAddState: {}", exc)
        await responder.show_screen(
            responder.l10n.sunshine.note_parse_error,
            reply_markup=place_cancel_kb(responder.l10n),
            force_new=True,
        )
        return

    await session.commit()
    await state.clear()
    await responder.send_card(
        responder.l10n.sunshine.note_saved.format(
            summary=html.escape(note.summary),
            when=html.escape(format_note_when(responder.l10n, note)),
        ),
        reply_markup=note_saved_kb(responder.l10n),
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "note_done"))
async def cb_note_done(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    responder: Responder,
) -> None:
    """Admin callback marking a context note as done and refreshing the current page."""
    _ = callback

    repo = SunshineRepository(session)
    updated = await repo.mark_note_done(callback_data.item_id)
    if updated:
        await session.commit()
        banner = responder.l10n.sunshine.note_marked_done.format(id=callback_data.item_id)
    else:
        banner = responder.l10n.sunshine.note_not_found

    await _render_notes_list(
        session=session,
        responder=responder,
        page=callback_data.page,
        banner=banner,
    )


