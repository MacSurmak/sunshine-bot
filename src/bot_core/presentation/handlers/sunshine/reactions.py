"""Digest five-point rating callback handlers and badge formatting.

Responsibility:
    Presentation handlers for sunshine-bot `reactions` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `reactions` handlers to this module.
"""


from __future__ import annotations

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
    RATING_WEIGHTS,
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


@router.callback_query(SunshineCb.filter(F.action == "noop"))
async def cb_noop(callback: CallbackQuery) -> None:
    """No-op handler for read-only inline status badges (already acked by middleware)."""
    _ = callback


def _reaction_badge_text(
    reaction: DigestReaction,
    actor_raw: str,
) -> str:
    """Builds a read-only inline button label confirming the recorded 5-point rating."""
    return f"⭐ {reaction.value}/5 · {actor_raw}"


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
    """Persists a 5-point digest rating and updates only reply_markup to preserve Rich Message blocks."""
    reaction_map: dict[str, tuple[DigestReaction, float]] = {
        DigestReaction.RATE_1.value: (DigestReaction.RATE_1, RATING_WEIGHTS["1"]),
        DigestReaction.RATE_2.value: (DigestReaction.RATE_2, RATING_WEIGHTS["2"]),
        DigestReaction.RATE_3.value: (DigestReaction.RATE_3, RATING_WEIGHTS["3"]),
        DigestReaction.RATE_4.value: (DigestReaction.RATE_4, RATING_WEIGHTS["4"]),
        DigestReaction.RATE_5.value: (DigestReaction.RATE_5, RATING_WEIGHTS["5"]),
    }
    matched = reaction_map.get(callback_data.reaction)
    if matched is None:
        return

    reaction_enum, weight = matched
    repo = SunshineRepository(session)
    digest = await repo.set_reaction(callback_data.digest_id, reaction_enum, weight)
    if digest is None:
        await responder.show_screen(
            responder.l10n.sunshine.reaction_missing,
            reply_markup=back_to_main_kb(responder.l10n),
        )
        return

    if digest.base_word.strip():
        word_label = digest.display_word.strip() or digest.base_word.strip()
        space = nickname_space_store.space if nickname_space_store is not None else None
        gender = resolve_word_gender(digest.base_word, space=space)
        await repo.upsert_word_rating(
            word=word_label,
            rating=int(reaction_enum.value),
            gender=gender,
            lemma=digest.base_word,
        )
    deliveries = await repo.list_deliveries(digest.id)
    await session.commit()
    logger.info(
        "Digest rating saved: digest_id={}, word={}, rating={}, weight={}, actor={}",
        digest.id,
        digest.base_word,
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


