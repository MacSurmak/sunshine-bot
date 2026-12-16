"""Repository for sunshine-bot digests, shortlist cooldowns, and context notes.

Responsibility:
    Encapsulates all SQLAlchemy 2.x async queries for `DailyDigest`, `ShortlistLog`,
    and `ContextNote` using the request-scoped or job-scoped `AsyncSession`.

Invariants:
    - Never opens its own engine or session; strictly reuses the injected `AsyncSession`.
    - All timestamps are persisted and queried in UTC.

Dependencies:
    datetime, json, sqlalchemy, bot_core.domain.sunshine.

Extension Point:
    Add Phase 2/3 queries (e.g. Immich photo memory history) as new methods here.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from sqlalchemy import desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestReaction,
    DigestType,
    ShortlistLog,
)

_FAVORITE_REACTIONS: Final[tuple[str, ...]] = (
    DigestReaction.HEART.value,
    DigestReaction.LAUGH.value,
)


class SunshineRepository:
    """Async data-access layer for digests, reactions, shortlists, and context notes."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_digest(
        self,
        *,
        user_id: int,
        digest_type: DigestType,
        base_word: str,
        display_word: str,
        word_source: str,
        html_text: str,
        weather_json: str,
    ) -> DailyDigest:
        """Persists a newly generated digest and returns the flushed ORM instance."""
        record = DailyDigest(
            user_id=user_id,
            digest_type=digest_type.value,
            base_word=base_word,
            display_word=display_word,
            word_source=word_source,
            html_text=html_text,
            weather_json=weather_json,
        )
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_digest_by_id(self, digest_id: int) -> DailyDigest | None:
        """Fetches a digest by primary key."""
        return await self._session.get(DailyDigest, digest_id)

    async def set_reaction(
        self,
        digest_id: int,
        reaction: DigestReaction,
        weight: float,
    ) -> DailyDigest | None:
        """Updates the user's reaction and sampler weight on a delivered digest."""
        digest = await self._session.get(DailyDigest, digest_id)
        if digest is None:
            return None
        digest.reaction = reaction.value
        digest.reaction_weight = weight
        digest.reacted_at = datetime.now(tz=UTC)
        await self._session.flush()
        return digest

    async def list_recent_digests(self, user_id: int, limit: int) -> list[DailyDigest]:
        """Returns the most recent digests for a user ordered newest-first."""
        stmt = (
            select(DailyDigest)
            .where(DailyDigest.user_id == user_id)
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def list_digests_since(
        self,
        user_id: int,
        since_utc: datetime,
    ) -> list[DailyDigest]:
        """Returns all digests for a user since a UTC cutoff for sampler state."""
        stmt = (
            select(DailyDigest)
            .where(
                DailyDigest.user_id == user_id,
                DailyDigest.created_at >= since_utc,
            )
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def list_favorites_page(
        self,
        user_id: int,
        *,
        offset: int,
        limit: int,
    ) -> tuple[list[DailyDigest], int]:
        """Returns paginated favorite digests (`heart` or `laugh`) and total count."""
        base_filter = (
            DailyDigest.user_id == user_id,
            DailyDigest.reaction.in_(_FAVORITE_REACTIONS),
        )
        count_stmt = select(func.count()).select_from(DailyDigest).where(*base_filter)
        total = int((await self._session.execute(count_stmt)).scalar_one())

        rows_stmt = (
            select(DailyDigest)
            .where(*base_filter)
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
            .offset(offset)
            .limit(limit)
        )
        rows = list((await self._session.execute(rows_stmt)).scalars().all())
        return rows, total

    async def log_shortlist(self, shown_date: date, words: list[str]) -> ShortlistLog:
        """Records an offered shortlist batch for 3-day cooldown exclusion."""
        record = ShortlistLog(
            shown_date=shown_date,
            words_json=json.dumps(words, ensure_ascii=False),
        )
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_recent_shortlist_words(
        self,
        *,
        ref_date: date,
        cooldown_days: int = 3,
    ) -> set[str]:
        """Collects all words offered in shortlists within the last `cooldown_days`."""
        cutoff = ref_date - timedelta(days=cooldown_days)
        stmt = select(ShortlistLog.words_json).where(ShortlistLog.shown_date >= cutoff)
        rows = (await self._session.execute(stmt)).scalars().all()
        words: set[str] = set()
        for raw_json in rows:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str):
                        words.add(item)
        return words

    async def create_note(
        self,
        *,
        author_telegram_id: int,
        raw_text: str,
        summary: str,
        event_date: date | None,
        event_time: time | None,
        expires_at: datetime | None,
    ) -> ContextNote:
        """Persists a structured admin note or reminder."""
        note = ContextNote(
            author_telegram_id=author_telegram_id,
            raw_text=raw_text,
            summary=summary,
            event_date=event_date,
            event_time=event_time,
            expires_at=expires_at,
        )
        self._session.add(note)
        await self._session.flush()
        return note

    async def list_relevant_notes(
        self,
        *,
        ref_date: date,
        horizon_days: int = 2,
    ) -> list[ContextNote]:
        """Returns undone notes relevant to today or upcoming within `horizon_days`."""
        min_date = ref_date - timedelta(days=1)
        max_date = ref_date + timedelta(days=horizon_days)
        stmt = (
            select(ContextNote)
            .where(
                ContextNote.is_done.is_(False),
                or_(
                    ContextNote.event_date.is_(None),
                    ContextNote.event_date.between(min_date, max_date),
                ),
            )
            .order_by(ContextNote.event_date.asc().nulls_last(), ContextNote.id.asc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def list_all_active_notes(self, limit: int = 20) -> list[ContextNote]:
        """Returns all active (undone) notes for admin inspection."""
        stmt = (
            select(ContextNote)
            .where(ContextNote.is_done.is_(False))
            .order_by(ContextNote.event_date.asc().nulls_last(), desc(ContextNote.id))
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def mark_note_done(self, note_id: int) -> bool:
        """Marks a context note as completed; returns False when not found."""
        note = await self._session.get(ContextNote, note_id)
        if note is None:
            return False
        note.is_done = True
        await self._session.flush()
        return True
