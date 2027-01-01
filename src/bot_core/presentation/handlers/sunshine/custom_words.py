"""Admin personal custom words list, add FSM, and deletion handlers.

Responsibility:
    Presentation handlers for sunshine-bot `custom_words` flows (`favorite` / `blocked`).

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `custom_words` handlers to this module.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Final

from aiogram import F
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.custom_words import (
    WordEmbedWorker,
    add_custom_words,
    parse_words_text,
)
from bot_core.domain.models import User
from bot_core.domain.sunshine import (
    CUSTOM_WORD_STATUS_EMOJI,
    CustomWord,
    CustomWordStatus,
)
from bot_core.infrastructure.clients.embedder import EmbedderClient
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpaceStore,
)
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import (
    PageCb,
    SunshineCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    admin_router,
)
from bot_core.presentation.keyboards.paginator import (
    paginate_sequence,
)
from bot_core.presentation.keyboards.sunshine_kb import (
    CUSTOM_WORDS_PAGE_SCOPE,
    custom_words_kb,
    place_cancel_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.states import CustomWordAddState

_CUSTOM_WORDS_PAGE_SIZE: Final[int] = 6


def _format_custom_words_html(
    *,
    items: Sequence[CustomWord],
    total_count: int,
    space_store: NicknameSpaceStore | None,
    pending_lemmas: frozenset[str],
    l10n: LexiconSchema,
    banner: str = "",
) -> str:
    lines: list[str] = []
    if banner:
        lines.append(banner)
        lines.append("")
    lines.append(l10n.sunshine.custom_words_title.format(count=total_count))
    if not items:
        lines.append("")
        lines.append(l10n.sunshine.custom_words_empty)
        return "\n".join(lines)
    lines.append("")
    vocab: Mapping[str, int] = space_store.space.word_to_index if space_store is not None else {}
    for item in items:
        if item.lemma in vocab:
            vec_badge = "✓"
        elif item.lemma in pending_lemmas:
            vec_badge = "⏳"
        else:
            vec_badge = "○"
        status_badge = CUSTOM_WORD_STATUS_EMOJI.get(item.status, "❤️")
        lines.append(f"• {vec_badge} <b>{html.escape(item.word)}</b> — {status_badge}")
    return "\n".join(lines)


async def _render_custom_words(
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    embed_worker: WordEmbedWorker | None,
    responder: Responder,
    page: int = 1,
    banner: str = "",
    force_new: bool = False,
) -> None:
    repo = SunshineRepository(session)
    items = await repo.list_custom_words()
    page_slice = paginate_sequence(items, page=page, page_size=_CUSTOM_WORDS_PAGE_SIZE)
    vocab: Mapping[str, int] = (
        nickname_space_store.space.word_to_index if nickname_space_store is not None else {}
    )
    pending: frozenset[str] = (
        embed_worker.pending_lemmas() if embed_worker is not None else frozenset()
    )
    body = _format_custom_words_html(
        items=page_slice.items,
        total_count=page_slice.total_items,
        space_store=nickname_space_store,
        pending_lemmas=pending,
        l10n=responder.l10n,
        banner=banner,
    )
    await responder.show_screen(
        body,
        reply_markup=custom_words_kb(
            responder.l10n,
            page_slice.items,
            page=page_slice.page,
            total_pages=page_slice.total_pages,
            vocab=vocab,
            pending_lemmas=pending,
        ),
        force_new=force_new,
    )


async def _save_and_embed_words(
    *,
    raw_text: str,
    user: User,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    embedder_client: EmbedderClient | None,
    embed_worker: WordEmbedWorker | None,
    l10n: LexiconSchema,
) -> str:
    words = parse_words_text(raw_text)
    if not words:
        return l10n.sunshine.custom_words_add_prompt

    result = await add_custom_words(
        words=words,
        status=CustomWordStatus.FAVORITE,
        session=session,
        space_store=nickname_space_store,
        embed_worker=embed_worker,
        embedder=embedder_client,
        notify_chat_id=user.telegram_id,
    )
    if result.embed_status == "queued":
        embed_note = f" (векторы для {len(result.queued_for_embed)} сл. считаются в фоне)"
    elif result.embed_status == "embedded":
        embed_note = f" (векторов добавлено в .npz: {result.embedded_count})"
    elif result.embed_status == "already_in_space":
        embed_note = " (все слова уже есть в .npz)"
    elif result.embed_status == "already_queued":
        embed_note = " (векторы уже в очереди)"
    elif result.embed_status == "embedder_error":
        err_detail = (
            html.escape(result.embed_error) if result.embed_error is not None else "unknown error"
        )
        embed_note = f" (ошибка векторизации: {err_detail})"
    else:
        embed_note = " (эмбеддер не настроен)"

    return l10n.sunshine.custom_words_added.format(
        added=html.escape(", ".join(result.added)),
        embed_note=embed_note,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "custom_words"))
async def cb_custom_words(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Admin callback opening the paginated personal custom words screen."""
    _ = callback
    await _render_custom_words(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=1,
    )


@admin_router.callback_query(PageCb.filter(F.scope == CUSTOM_WORDS_PAGE_SCOPE))
async def cb_custom_words_page(
    callback: CallbackQuery,
    callback_data: PageCb,
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Navigates between pages of personal custom words."""
    _ = callback
    await _render_custom_words(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=callback_data.page,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "word_add"))
async def cb_custom_word_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    responder: Responder,
) -> None:
    """Enters FSM to accept one or more new favorite words via chat message."""
    _ = callback
    await state.set_state(CustomWordAddState.waiting_words)
    await responder.show_screen(
        responder.l10n.sunshine.custom_words_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@admin_router.message(CustomWordAddState.waiting_words, F.text)
async def msg_custom_word_add(
    message: Message,
    state: FSMContext,
    *,
    session: AsyncSession,
    user: User,
    nickname_space_store: NicknameSpaceStore | None,
    embedder_client: EmbedderClient | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Saves submitted favorite words immediately and schedules/runs OOV vectorization."""
    await state.clear()
    banner = await _save_and_embed_words(
        raw_text=message.text if message.text is not None else "",
        user=user,
        session=session,
        nickname_space_store=nickname_space_store,
        embedder_client=embedder_client,
        embed_worker=embed_worker,
        l10n=responder.l10n,
    )
    await _render_custom_words(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=1,
        banner=banner,
        force_new=True,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "word_del"))
async def cb_custom_word_delete(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Deletes a custom word by ID and refreshes the current page in place."""
    _ = callback
    repo = SunshineRepository(session)
    items = await repo.list_custom_words()
    target = next((item for item in items if item.id == callback_data.item_id), None)
    banner = ""
    if target is not None:
        await repo.delete_custom_word(target.word)
        await session.commit()
        banner = responder.l10n.sunshine.custom_words_deleted.format(
            word=html.escape(target.word)
        )
    await _render_custom_words(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=callback_data.page,
        banner=banner,
    )
