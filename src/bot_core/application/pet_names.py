"""Canonical application helper for saving curated pet names and projecting OOV embeddings.

Responsibility:
    Persists admin-added pet names to PostgreSQL and, for any out-of-vocabulary
    words, formats prompts using `NicknameSpace.meta["instruction_template"]`,
    queries the on-demand `EmbedderClient`, and atomically appends the projected
    ABTT+PCA vectors into `nicknames_space.npz`.

Invariants:
    - Single canonical implementation shared by `ChatAgentService` and inline
      admin handlers (zero duplicated embedding/status logic).
    - Zero silent fallbacks: returns exact `embed_status` and `embed_error` on
      any `EmbedderError` or `SamplerError`.

Dependencies:
    collections.abc, dataclasses, loguru, sqlalchemy.ext.asyncio,
    bot_core.infrastructure.clients.embedder,
    bot_core.infrastructure.db.repos.sunshine_repo,
    bot_core.infrastructure.nicknames.sampler.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.infrastructure.clients.embedder import EmbedderClient, EmbedderError
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpaceStore,
    SamplerError,
    format_embedding_prompts,
)


@dataclass(frozen=True)
class PetNameAddResult:
    """Structured outcome of saving pet names and vectorizing OOV entries."""

    added: tuple[str, ...]
    embedded_count: int
    embed_status: str
    embed_error: str | None


async def save_and_embed_pet_names(
    *,
    words: Sequence[str],
    added_by: int,
    session: AsyncSession,
    space_store: NicknameSpaceStore | None,
    embedder: EmbedderClient | None,
    source: str = "manual",
) -> PetNameAddResult:
    """Persists pet names in DB and appends exact ABTT+PCA vectors for OOV words."""
    repo = SunshineRepository(session)
    saved: list[str] = []
    for word in words:
        await repo.add_pet_name(word=word, added_by=added_by, source=source)
        saved.append(word)
    await session.commit()

    if space_store is None or embedder is None:
        return PetNameAddResult(
            added=tuple(saved),
            embedded_count=0,
            embed_status="embedder_or_space_not_configured",
            embed_error=None,
        )

    space = space_store.space
    missing = [w for w in saved if w.lower() not in space.word_to_index]
    if not missing:
        return PetNameAddResult(
            added=tuple(saved),
            embedded_count=0,
            embed_status="already_in_space",
            embed_error=None,
        )

    try:
        prompts = format_embedding_prompts(space, missing)
        raw_vectors = await embedder.embed_texts(
            prompts,
            expected_dim=int(space.mu.shape[0]),
        )
        embedded_count = await space_store.append_words(missing, raw_vectors)
    except (EmbedderError, SamplerError) as exc:
        logger.error("On-demand pet name embedding failed: {}", exc)
        return PetNameAddResult(
            added=tuple(saved),
            embedded_count=0,
            embed_status="embedder_error",
            embed_error=str(exc),
        )

    return PetNameAddResult(
        added=tuple(saved),
        embedded_count=embedded_count,
        embed_status="embedded",
        embed_error=None,
    )
