"""Digest three-tier reaction callback handlers and badge formatting.

Responsibility:
    Presentation handlers for sunshine-bot whole-digest `reactions` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n` or emoji reaction badges).
    - Whole-digest reactions (`like`, `ok`, `meh`) are always persisted on `DailyDigest`.
    - `word_ratings` is updated ONLY when `digest.word_source` is `"taste"` or `"explore"`
      so favorite/pinned/reused nicknames are never overwritten by reactions to other topics.

Dependencies:
    typing, aiogram, loguru, sqlalchemy, bot_core.application.*, bot_core.domain.*,
    bot_core.infrastructure.*, bot_core.presentation.*.

Extension Point:
    Add new `reactions` handlers to this module.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

from aiogram import F
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.word_ratings import (
    resolve_word_gender,
)
from bot_core.domain.models import User
from bot_core.domain.sunshine import DigestReaction
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpaceStore,
)
from bot_core.presentation.callbacks import (
    DigestReactCb,
    SunshineCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    router,
)
from bot_core.presentation.keyboards.common_kb import back_to_main_kb
from bot_core.presentation.keyboards.sunshine_kb import (
    post_reaction_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder

# Maps reaction string -> (enum, reaction_weight, emoji_badge, word_rating_for_new_words)
_REACTION_META: Final[MappingProxyType[str, tuple[DigestReaction, float, str, int]]] = MappingProxyType(
    {
        DigestReaction.LIKE.value: (DigestReaction.LIKE, 1.0, "❤️", 5),
        DigestReaction.OK.value: (DigestReaction.OK, 0.0, "👌", 4),
        DigestReaction.MEH.value: (DigestReaction.MEH, -1.0, "👎", 2),
    }
)
_RATEABLE_WORD_SOURCES: Final[frozenset[str]] = frozenset({"taste", "explore"})


@router.callback_query(SunshineCb.filter(F.action == "noop"))
async def cb_noop(callback: CallbackQuery) -> None:
    """No-op handler for read-only inline status badges (already acked by middleware)."""
    _ = callback


def _reaction_badge_text(
    reaction: DigestReaction,
    actor_raw: str,
) -> str:
    """Builds a read-only inline button label confirming the recorded 3-tier reaction."""
    meta = _REACTION_META.get(reaction.value)
    emoji = meta[2] if meta is not None else "👌"
    return f"{emoji} · {actor_raw}"


@router.callback_query(DigestReactCb.filter())
async def cb_digest_reaction(
    callback: CallbackQuery,
    callback_data: DigestReactCb,
    *,
    session: AsyncSession,
    user: User,
    responder: Responder,
    nickname_space_store: NicknameSpaceStore | None = None,
) -> None:
    """Persists a 3-tier whole-digest reaction and updates only reply_markup in place."""
    matched = _REACTION_META.get(callback_data.reaction)
    if matched is None:
        return

    reaction_enum, weight, _, word_rating = matched
    repo = SunshineRepository(session)
    digest = await repo.set_reaction(callback_data.digest_id, reaction_enum, weight)
    if digest is None:
        await responder.show_screen(
            responder.l10n.sunshine.reaction_missing,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    if digest.base_word.strip() and digest.word_source in _RATEABLE_WORD_SOURCES:
        stripped_display = digest.display_word.strip()
        word_label = stripped_display if stripped_display else digest.base_word.strip()
        space = nickname_space_store.space if nickname_space_store is not None else None
        gender = resolve_word_gender(digest.base_word, space=space)
        await repo.upsert_word_rating(
            word=word_label,
            rating=word_rating,
            gender=gender,
            lemma=digest.base_word,
        )
    deliveries = await repo.list_deliveries(digest.id)
    await session.commit()
    logger.info(
        "Digest reaction saved: digest_id={}, word={}, word_source={}, reaction={}, weight={}, actor={}",
        digest.id,
        digest.base_word,
        digest.word_source,
        reaction_enum.value,
        weight,
        user.telegram_id,
    )
    actor_raw = user.full_name.strip() if user.full_name.strip() else (
        f"@{user.username}" if user.username else str(user.telegram_id)
    )
    badge = _reaction_badge_text(reaction_enum, actor_raw)
    if deliveries:
        for delivery in deliveries:
            delivery_l10n = responder.l10n_for(delivery.lang)
            await responder.edit_reply_markup(
                chat_id=delivery.chat_id,
                message_id=delivery.message_id,
                reply_markup=post_reaction_kb(
                    delivery_l10n,
                    is_admin=delivery.is_admin,
                    reaction_badge=badge,
                ),
                only_if_active=delivery.chat_id != user.telegram_id,
            )
    elif isinstance(callback.message, Message):
        await responder.edit_reply_markup(
            chat_id=callback.message.chat.id,
            message_id=callback.message.message_id,
            reply_markup=post_reaction_kb(
                responder.l10n,
                is_admin=user.is_admin,
                reaction_badge=badge,
            ),
        )
