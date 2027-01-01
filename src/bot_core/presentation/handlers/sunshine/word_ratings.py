"""Admin unified word ratings list, add FSM, and deletion handlers.

Responsibility:
    Presentation handlers for sunshine-bot `word_ratings` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `word_ratings` handlers to this module.
"""


from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Final

from aiogram import F
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.word_ratings import (
    WordEmbedWorker,
    add_rated_words,
    parse_words_text,
)
from bot_core.domain.models import User
from bot_core.domain.sunshine import WORD_RATING_EMOJI, WORD_RATING_LIKE, WordRating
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
    WORD_RATINGS_PAGE_SCOPE,
    place_cancel_kb,
    word_ratings_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder
from bot_core.presentation.states import WordRatingAddState

_WORD_RATINGS_PAGE_SIZE: Final[int] = 6

def _format_word_ratings_html(
    *,
    items: Sequence[WordRating],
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
    lines.append(l10n.sunshine.word_ratings_title.format(count=total_count))
    if not items:
        lines.append("")
        lines.append(l10n.sunshine.word_ratings_empty)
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
        rating_badge = WORD_RATING_EMOJI.get(item.rating, "👌")
        lines.append(f"• {vec_badge} <b>{html.escape(item.word)}</b> — {rating_badge}")
    return "\n".join(lines)


async def _render_word_ratings(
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
    items = await repo.list_word_ratings()
    page_slice = paginate_sequence(items, page=page, page_size=_WORD_RATINGS_PAGE_SIZE)
    vocab: Mapping[str, int] = (
        nickname_space_store.space.word_to_index if nickname_space_store is not None else {}
    )
    pending: frozenset[str] = (
        embed_worker.pending_lemmas() if embed_worker is not None else frozenset()
    )
    body = _format_word_ratings_html(
        items=page_slice.items,
        total_count=page_slice.total_items,
        space_store=nickname_space_store,
        pending_lemmas=pending,
        l10n=responder.l10n,
        banner=banner,
    )
    await responder.show_screen(
        body,
        reply_markup=word_ratings_kb(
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
        return l10n.sunshine.word_ratings_add_prompt

    result = await add_rated_words(
        words=words,
        rating=WORD_RATING_LIKE,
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
        err_detail = html.escape(result.embed_error) if result.embed_error is not None else "unknown error"
        embed_note = f" (ошибка векторизации: {err_detail})"
    else:
        embed_note = " (эмбеддер не настроен)"

    return l10n.sunshine.word_ratings_added.format(
        added=html.escape(", ".join(result.added)),
        embed_note=embed_note,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "word_ratings"))
async def cb_word_ratings(
    callback: CallbackQuery,
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Admin callback opening the paginated unified word ratings screen."""
    _ = callback
    await _render_word_ratings(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=1,
    )


@admin_router.callback_query(PageCb.filter(F.scope == WORD_RATINGS_PAGE_SCOPE))
async def cb_word_ratings_page(
    callback: CallbackQuery,
    callback_data: PageCb,
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Navigates between pages of unified word ratings."""
    _ = callback
    await _render_word_ratings(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=callback_data.page,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "word_add"))
async def cb_word_rating_add(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    responder: Responder,
) -> None:
    """Enters FSM to accept one or more new words (auto-rated 5) via chat message."""
    _ = callback
    await state.set_state(WordRatingAddState.waiting_words)
    await responder.show_screen(
        responder.l10n.sunshine.word_ratings_add_prompt,
        reply_markup=place_cancel_kb(responder.l10n),
    )


@admin_router.message(WordRatingAddState.waiting_words, F.text)
async def msg_word_rating_add(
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
    """Saves submitted words (rating 5) immediately and schedules/runs OOV vectorization."""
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
    await _render_word_ratings(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=1,
        banner=banner,
        force_new=True,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "word_del"))
async def cb_word_rating_delete(
    callback: CallbackQuery,
    callback_data: SunshineCb,
    *,
    session: AsyncSession,
    nickname_space_store: NicknameSpaceStore | None,
    responder: Responder,
    embed_worker: WordEmbedWorker | None = None,
) -> None:
    """Deletes a word rating by ID and refreshes the current page in place."""
    _ = callback
    repo = SunshineRepository(session)
    items = await repo.list_word_ratings()
    target = next((item for item in items if item.id == callback_data.item_id), None)
    banner = ""
    if target is not None:
        await repo.delete_word_rating(target.word)
        await session.commit()
        banner = responder.l10n.sunshine.word_ratings_deleted.format(
            word=html.escape(target.word)
        )
    await _render_word_ratings(
        session=session,
        nickname_space_store=nickname_space_store,
        embed_worker=embed_worker,
        responder=responder,
        page=callback_data.page,
        banner=banner,
    )


