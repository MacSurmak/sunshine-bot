"""Canonical application service for personal custom words and OOV vectorization.

Responsibility:
    Provides the Single Source of Truth for:
    - Parsing and normalizing word strings (`normalize_words`, `parse_words_text`).
    - Resolving grammatical gender (`infer_russian_gender`, `resolve_word_gender`).
    - Persisting personal nicknames in `word_overrides` (`favorite` / `blocked`) and
      either enqueueing OOV words to `WordEmbedWorker` (non-blocking) or embedding
      them synchronously via `EmbedderClient` when no background worker is attached.
    - Serialized background CPU embedding (`WordEmbedWorker`) that updates
      `nicknames_space.npz` atomically under `NicknameSpaceStore`.

Invariants:
    - Single unified entry point (`add_word_overrides`) — zero duplicated sync/async
      save logic across handlers and chat agent.
    - Zero numeric ratings on `word_overrides` — all ratings live strictly on `daily_digests`.
    - Zero silent fallbacks: background worker logs and forwards any `EmbedderError` /
      `SamplerError` explicitly to the admin.

Dependencies:
    asyncio, collections.abc, dataclasses, html, re, typing, loguru,
    sqlalchemy.ext.asyncio, bot_core.domain.sunshine,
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

from bot_core.domain.sunshine import WordOverrideStatus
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

_WORD_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,;\n]+")
_MAX_WORD_LEN: Final[int] = 64
KNOWN_WORD_GENDERS: Final[frozenset[str]] = frozenset({"masc", "femn", "neut"})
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


def resolve_word_gender(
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
            if label in KNOWN_WORD_GENDERS:
                return label
    if explicit_gender is not None:
        cleaned = explicit_gender.strip().lower()
        if cleaned in KNOWN_WORD_GENDERS:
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


def normalize_words(raw_words: Sequence[str]) -> list[str]:
    """Cleans whitespace/quotes and deduplicates words by lowercase lemma."""
    seen: set[str] = set()
    cleaned_words: list[str] = []
    for raw in raw_words:
        cleaned = " ".join(raw.split()).strip().strip("«»\"'")
        lemma = cleaned.lower()
        if not cleaned or len(cleaned) > _MAX_WORD_LEN or lemma in seen:
            continue
        seen.add(lemma)
        cleaned_words.append(cleaned)
    return cleaned_words


def parse_words_text(raw_text: str) -> list[str]:
    """Splits comma/semicolon/newline-separated words into normalized unique lemmas."""
    return normalize_words(_WORD_SPLIT_RE.split(raw_text))


@dataclass(frozen=True)
class WordAddResult:
    """Unified structured outcome of saving custom words and scheduling/running OOV vectorization."""

    added: tuple[str, ...]
    status: WordOverrideStatus
    embed_status: str
    queued_for_embed: tuple[str, ...] = ()
    already_in_space: tuple[str, ...] = ()
    embedded_count: int = 0
    embed_error: str | None = None


@dataclass(frozen=True)
class _EmbedJob:
    words: tuple[str, ...]
    genders: tuple[str, ...]
    notify_chat_id: int | None


class WordEmbedWorker:
    """Serialized background worker computing OOV word embeddings without blocking chat."""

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
        self._task = asyncio.create_task(self._run_loop(), name="word_embed_worker")

    async def stop(self) -> None:
        """Gracefully cancels and awaits the background consumer task on shutdown."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            logger.debug("WordEmbedWorker task cancelled on shutdown")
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
        for word in normalize_words(words):
            lemma = word.lower()
            if lemma in vocab or lemma in self._pending:
                continue
            self._pending.add(lemma)
            to_queue.append(word)
            to_queue_genders.append(
                resolve_word_gender(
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
                "Background word embedding finished: words={}, embedded_count={}",
                missing,
                embedded_count,
            )
            if job.notify_chat_id is not None and self._notify_cb is not None:
                joined = html.escape(", ".join(missing))
                await self._notify_cb(
                    job.notify_chat_id,
                    f"✅ Векторы слов готовы: <b>{joined}</b> (добавлено в .npz: {embedded_count}).",
                )
        except (EmbedderError, SamplerError) as exc:
            logger.error("Background word embedding failed for {}: {}", words, exc)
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


async def add_word_overrides(
    *,
    words: Sequence[str],
    status: WordOverrideStatus = WordOverrideStatus.FAVORITE,
    session: AsyncSession,
    space_store: NicknameSpaceStore | None,
    embed_worker: WordEmbedWorker | None = None,
    embedder: EmbedderClient | None = None,
    notify_chat_id: int | None = None,
    genders: Mapping[str, str] | None = None,
) -> WordAddResult:
    """Persists personal words in `word_overrides` (`favorite` / `blocked`) and vectorizes OOV."""
    normalized = normalize_words(words)
    space = space_store.space if space_store is not None else None
    resolved_genders: dict[str, str] = {}
    repo = SunshineRepository(session)
    for word in normalized:
        gender = resolve_word_gender(
            word,
            explicit_gender=_lookup_explicit_gender(word, genders),
            space=space,
        )
        resolved_genders[word.lower()] = gender
        await repo.upsert_word_override(word=word, status=status, gender=gender)
    await session.commit()

    if space_store is None:
        return WordAddResult(
            added=tuple(normalized),
            status=status,
            embed_status="embedder_or_space_not_configured",
        )

    vocab = space_store.space.word_to_index
    already = tuple(w for w in normalized if w.lower() in vocab)

    if embed_worker is not None:
        if not embed_worker.is_configured:
            return WordAddResult(
                added=tuple(normalized),
                status=status,
                already_in_space=already,
                embed_status="embedder_or_space_not_configured",
            )
        queued = embed_worker.enqueue(
            normalized,
            genders=resolved_genders,
            notify_chat_id=notify_chat_id,
        )
        if queued:
            embed_status = "queued"
        elif len(already) == len(normalized):
            embed_status = "already_in_space"
        else:
            embed_status = "already_queued"
        return WordAddResult(
            added=tuple(normalized),
            status=status,
            queued_for_embed=queued,
            already_in_space=already,
            embed_status=embed_status,
        )

    return await _embed_words_sync(
        normalized=normalized,
        status=status,
        already=already,
        resolved_genders=resolved_genders,
        space_store=space_store,
        embedder=embedder,
    )


async def _embed_words_sync(
    *,
    normalized: Sequence[str],
    status: WordOverrideStatus,
    already: tuple[str, ...],
    resolved_genders: Mapping[str, str],
    space_store: NicknameSpaceStore,
    embedder: EmbedderClient | None,
) -> WordAddResult:
    if embedder is None:
        return WordAddResult(
            added=tuple(normalized),
            status=status,
            already_in_space=already,
            embed_status="embedder_or_space_not_configured",
        )
    live_space = space_store.space
    missing = [w for w in normalized if w.lower() not in live_space.word_to_index]
    if not missing:
        return WordAddResult(
            added=tuple(normalized),
            status=status,
            already_in_space=already,
            embed_status="already_in_space",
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
        logger.error("On-demand word embedding failed: {}", exc)
        return WordAddResult(
            added=tuple(normalized),
            status=status,
            already_in_space=already,
            embed_status="embedder_error",
            embed_error=str(exc),
        )
    return WordAddResult(
        added=tuple(normalized),
        status=status,
        already_in_space=already,
        embedded_count=embedded_count,
        embed_status="embedded",
    )
