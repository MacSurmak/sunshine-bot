"""Canonical application service for curated pet names and async background OOV embedding.

Responsibility:
    Provides the Single Source of Truth for:
    - Parsing and normalizing pet-name strings (`normalize_pet_words`, `parse_pet_words_text`).
    - Fast non-blocking persistence (`save_pet_names_async`) that commits to PostgreSQL
      immediately and enqueues out-of-vocabulary words to `PetNameEmbedWorker`.
    - Serialized background CPU embedding (`PetNameEmbedWorker`) that updates
      `nicknames_space.npz` atomically under `NicknameSpaceStore` and notifies the admin
      once vectors are ready (or reports an explicit error).
    - Direct synchronous helper (`save_and_embed_pet_names`) for CLI/testing parity.

Invariants:
    - Zero duplicated word normalization or embedding status logic across handlers and agent.
    - Zero silent fallbacks: background worker logs and forwards any `EmbedderError` /
      `SamplerError` explicitly to the admin.
    - Single serialized queue guarantees zero concurrent `llama-embedding` subprocesses.

Dependencies:
    asyncio, collections.abc, dataclasses, re, typing, loguru, sqlalchemy.ext.asyncio,
    bot_core.infrastructure.clients.embedder,
    bot_core.infrastructure.db.repos.sunshine_repo,
    bot_core.infrastructure.nicknames.sampler.
"""

from __future__ import annotations

import asyncio
import html
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.infrastructure.clients.embedder import EmbedderClient, EmbedderError
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    GENDER_LABELS,
    NicknameSpace,
    NicknameSpaceStore,
    SamplerError,
    format_embedding_prompts,
)

type EmbedNotifyCallback = Callable[[int, str], Awaitable[None]]

_PET_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,;\n]+")
_MAX_PET_WORD_LEN: Final[int] = 64
KNOWN_PET_GENDERS: Final[frozenset[str]] = frozenset({"masc", "femn", "neut"})
_MASC_SUFFIXES: Final[tuple[str, ...]] = (
    "ий",
    "ый",
    "ой",
    "чик",
    "щик",
    "ёнок",
    "онок",
    "енок",
    "унок",
    "ок",
    "ёк",
    "ик",
    "ак",
    "як",
    "ун",
    "ан",
    "ян",
    "он",
    "ин",
    "ец",
    "ич",
    "арь",
    "тель",
)
_NEUT_SUFFIXES: Final[tuple[str, ...]] = (
    "ышко",
    "ушко",
    "юшко",
    "ишко",
    "ечко",
    "очко",
    "ичко",
    "ко",
    "це",
    "цо",
    "ье",
    "ие",
    "мя",
    "о",
    "е",
    "ё",
)
_FEMN_SUFFIXES: Final[tuple[str, ...]] = (
    "ка",
    "чка",
    "ша",
    "ня",
    "ля",
    "ся",
    "тя",
    "зя",
    "дя",
    "а",
    "я",
)
_HARD_CONSONANTS: Final[str] = "бвгджзйклмнпрстфхцчшщ"


def infer_russian_gender(word: str) -> str:
    """Deterministically infers grammatical gender (`masc`, `femn`, `neut`, or `unknown`)."""
    tokens = word.strip().lower().split()
    head = tokens[-1].strip("«»\"'.,!?;:-") if tokens else ""
    if not head:
        return "unknown"
    if head.endswith(_MASC_SUFFIXES):
        return "masc"
    if head.endswith(_NEUT_SUFFIXES):
        return "neut"
    if head.endswith(_FEMN_SUFFIXES):
        return "femn"
    return "masc" if head[-1] in _HARD_CONSONANTS else "unknown"


def resolve_pet_name_gender(
    word: str,
    *,
    explicit_gender: str | None = None,
    space: NicknameSpace | None = None,
) -> str:
    """Resolves grammatical gender via `.npz` OpenCorpora -> explicit OOV override -> Russian suffix."""
    lemma = word.strip().lower()
    if space is not None:
        idx = space.word_to_index.get(lemma)
        if idx is not None:
            label = GENDER_LABELS.get(int(space.gender[idx]), "none")
            if label in KNOWN_PET_GENDERS:
                return label
    if explicit_gender is not None:
        cleaned = explicit_gender.strip().lower()
        if cleaned in KNOWN_PET_GENDERS:
            return cleaned
    return infer_russian_gender(lemma)


def _lookup_explicit_gender(word: str, genders: Mapping[str, str] | None) -> str | None:
    if not genders:
        return None
    direct = genders.get(word)
    if direct is not None:
        return direct
    lemma = word.strip().lower()
    for key, val in genders.items():
        if key.strip().lower() == lemma:
            return val
    return None


def normalize_pet_words(raw_words: Sequence[str]) -> list[str]:
    """Cleans whitespace/quotes and deduplicates pet-name words by lowercase lemma."""
    seen: set[str] = set()
    cleaned_words: list[str] = []
    for raw in raw_words:
        cleaned = " ".join(raw.split()).strip().strip("«»\"'")
        lemma = cleaned.lower()
        if not cleaned or len(cleaned) > _MAX_PET_WORD_LEN or lemma in seen:
            continue
        seen.add(lemma)
        cleaned_words.append(cleaned)
    return cleaned_words


def parse_pet_words_text(raw_text: str) -> list[str]:
    """Splits comma/semicolon/newline-separated pet names into normalized unique words."""
    return normalize_pet_words(_PET_SPLIT_RE.split(raw_text))


@dataclass(frozen=True)
class PetNameAddResult:
    """Structured outcome of synchronous pet-name save and OOV vectorization."""

    added: tuple[str, ...]
    embedded_count: int
    embed_status: str
    embed_error: str | None


@dataclass(frozen=True)
class PetNameSaveQueuedResult:
    """Structured outcome of non-blocking pet-name save + background embedding enqueue."""

    added: tuple[str, ...]
    queued_for_embed: tuple[str, ...]
    already_in_space: tuple[str, ...]
    embed_status: str


@dataclass(frozen=True)
class _EmbedJob:
    words: tuple[str, ...]
    genders: tuple[str, ...]
    notify_chat_id: int | None


class PetNameEmbedWorker:
    """Serialized background worker computing OOV pet-name embeddings without blocking chat."""

    def __init__(
        self,
        *,
        space_store: NicknameSpaceStore | None,
        embedder: EmbedderClient | None,
        notify_cb: EmbedNotifyCallback | None = None,
    ) -> None:
        self._space_store = space_store
        self._embedder = embedder
        self._notify_cb = notify_cb
        self._queue: asyncio.Queue[_EmbedJob] = asyncio.Queue()
        self._pending: set[str] = set()
        self._task: asyncio.Task[None] | None = None

    @property
    def is_configured(self) -> bool:
        """Returns True when both `NicknameSpaceStore` and `EmbedderClient` are available."""
        return self._space_store is not None and self._embedder is not None

    def pending_lemmas(self) -> frozenset[str]:
        """Returns lowercase lemmas currently queued or actively being vectorized."""
        return frozenset(self._pending)

    def start(self) -> None:
        """Starts the background consumer task if configured and not already running."""
        if not self.is_configured:
            return
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._run_loop(), name="pet_name_embed_worker")

    async def stop(self) -> None:
        """Gracefully cancels and awaits the background consumer task on shutdown."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            logger.debug("PetNameEmbedWorker task cancelled on shutdown")
        self._task = None

    def enqueue(
        self,
        words: Sequence[str],
        *,
        genders: Mapping[str, str] | None = None,
        notify_chat_id: int | None = None,
    ) -> tuple[str, ...]:
        """Queues OOV words not yet in `.npz` or already pending; returns newly queued words."""
        if self._space_store is None or self._embedder is None:
            return ()
        space = self._space_store.space
        vocab = space.word_to_index
        to_queue: list[str] = []
        to_queue_genders: list[str] = []
        for word in normalize_pet_words(words):
            lemma = word.lower()
            if lemma in vocab or lemma in self._pending:
                continue
            self._pending.add(lemma)
            to_queue.append(word)
            to_queue_genders.append(
                resolve_pet_name_gender(
                    word,
                    explicit_gender=_lookup_explicit_gender(word, genders),
                    space=space,
                )
            )
        if not to_queue:
            return ()
        self._queue.put_nowait(
            _EmbedJob(
                words=tuple(to_queue),
                genders=tuple(to_queue_genders),
                notify_chat_id=notify_chat_id,
            )
        )
        return tuple(to_queue)

    async def drain_for_tests(self) -> None:
        """Waits until all queued embedding jobs have completed (for deterministic tests)."""
        await self._queue.join()

    async def _process_job(self, job: _EmbedJob) -> None:
        if self._space_store is None or self._embedder is None:
            return
        words = list(job.words)
        try:
            space = self._space_store.space
            missing_pairs = [
                (w, g)
                for w, g in zip(words, job.genders, strict=True)
                if w.lower() not in space.word_to_index
            ]
            if not missing_pairs:
                return
            missing = [w for w, _ in missing_pairs]
            missing_genders = [g for _, g in missing_pairs]
            prompts = format_embedding_prompts(space, missing)
            raw_vectors = await self._embedder.embed_texts(
                prompts,
                expected_dim=int(space.mu.shape[0]),
            )
            embedded_count = await self._space_store.append_words(
                missing,
                raw_vectors,
                genders=missing_genders,
            )
            logger.info(
                "Background pet-name embedding finished: words={}, embedded_count={}",
                missing,
                embedded_count,
            )
            if job.notify_chat_id is not None and self._notify_cb is not None:
                joined = html.escape(", ".join(missing))
                await self._notify_cb(
                    job.notify_chat_id,
                    f"✅ Векторы прозвищ готовы: <b>{joined}</b> (добавлено в .npz: {embedded_count}).",
                )
        except (EmbedderError, SamplerError) as exc:
            logger.error("Background pet-name embedding failed for {}: {}", words, exc)
            if job.notify_chat_id is not None and self._notify_cb is not None:
                joined = html.escape(", ".join(words))
                await self._notify_cb(
                    job.notify_chat_id,
                    f"⚠️ Не удалось посчитать векторы для <b>{joined}</b>: {html.escape(str(exc))}",
                )
        finally:
            for word in words:
                self._pending.discard(word.lower())

    async def _run_loop(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                await self._process_job(job)
            finally:
                self._queue.task_done()


async def save_pet_names_async(
    *,
    words: Sequence[str],
    added_by: int,
    session: AsyncSession,
    space_store: NicknameSpaceStore | None,
    embed_worker: PetNameEmbedWorker | None,
    notify_chat_id: int | None = None,
    source: str = "manual",
    genders: Mapping[str, str] | None = None,
) -> PetNameSaveQueuedResult:
    """Persists pet names immediately and schedules OOV vectorization in the background."""
    normalized = normalize_pet_words(words)
    space = space_store.space if space_store is not None else None
    resolved_genders: dict[str, str] = {}
    repo = SunshineRepository(session)
    for word in normalized:
        gender = resolve_pet_name_gender(
            word,
            explicit_gender=_lookup_explicit_gender(word, genders),
            space=space,
        )
        resolved_genders[word.lower()] = gender
        await repo.add_pet_name(word=word, added_by=added_by, source=source, gender=gender)
    await session.commit()

    if space_store is None or embed_worker is None or not embed_worker.is_configured:
        return PetNameSaveQueuedResult(
            added=tuple(normalized),
            queued_for_embed=(),
            already_in_space=(),
            embed_status="embedder_or_space_not_configured",
        )

    vocab = space_store.space.word_to_index
    already = tuple(w for w in normalized if w.lower() in vocab)
    queued = embed_worker.enqueue(
        normalized,
        genders=resolved_genders,
        notify_chat_id=notify_chat_id,
    )
    if queued:
        status = "queued"
    elif len(already) == len(normalized):
        status = "already_in_space"
    else:
        status = "already_queued"
    return PetNameSaveQueuedResult(
        added=tuple(normalized),
        queued_for_embed=queued,
        already_in_space=already,
        embed_status=status,
    )


async def save_and_embed_pet_names(
    *,
    words: Sequence[str],
    added_by: int,
    session: AsyncSession,
    space_store: NicknameSpaceStore | None,
    embedder: EmbedderClient | None,
    source: str = "manual",
    genders: Mapping[str, str] | None = None,
) -> PetNameAddResult:
    """Persists pet names in DB and synchronously appends exact ABTT+PCA vectors for OOV words."""
    normalized = normalize_pet_words(words)
    space = space_store.space if space_store is not None else None
    resolved_genders: dict[str, str] = {}
    repo = SunshineRepository(session)
    for word in normalized:
        gender = resolve_pet_name_gender(
            word,
            explicit_gender=_lookup_explicit_gender(word, genders),
            space=space,
        )
        resolved_genders[word.lower()] = gender
        await repo.add_pet_name(word=word, added_by=added_by, source=source, gender=gender)
    await session.commit()

    if space_store is None or embedder is None:
        return PetNameAddResult(
            added=tuple(normalized),
            embedded_count=0,
            embed_status="embedder_or_space_not_configured",
            embed_error=None,
        )

    live_space = space_store.space
    missing = [w for w in normalized if w.lower() not in live_space.word_to_index]
    if not missing:
        return PetNameAddResult(
            added=tuple(normalized),
            embedded_count=0,
            embed_status="already_in_space",
            embed_error=None,
        )

    missing_genders = [resolved_genders[w.lower()] for w in missing]
    try:
        prompts = format_embedding_prompts(live_space, missing)
        raw_vectors = await embedder.embed_texts(
            prompts,
            expected_dim=int(live_space.mu.shape[0]),
        )
        embedded_count = await space_store.append_words(
            missing,
            raw_vectors,
            genders=missing_genders,
        )
    except (EmbedderError, SamplerError) as exc:
        logger.error("On-demand pet name embedding failed: {}", exc)
        return PetNameAddResult(
            added=tuple(normalized),
            embedded_count=0,
            embed_status="embedder_error",
            embed_error=str(exc),
        )

    return PetNameAddResult(
        added=tuple(normalized),
        embedded_count=embedded_count,
        embed_status="embedded",
        embed_error=None,
    )
