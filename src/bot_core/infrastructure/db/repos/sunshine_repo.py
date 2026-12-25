"""Repository for sunshine-bot digests, shortlist cooldowns, context notes, and saved places.

Responsibility:
    Encapsulates all SQLAlchemy 2.x async queries for `DailyDigest`, `ShortlistLog`,
    `ContextNote`, and `SavedPlace` using the request-scoped or job-scoped `AsyncSession`.

Invariants:
    - Never opens its own engine or session; strictly reuses the injected `AsyncSession`.
    - All timestamps are persisted and queried in UTC.
    - `set_current_place` atomically guarantees strictly ONE `SavedPlace.is_current=True`.

Dependencies:
    datetime, json, sqlalchemy, bot_core.domain.sunshine.

Extension Point:
    Add new domain repository queries as explicit typed methods here.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from sqlalchemy import desc, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestDelivery,
    DigestReaction,
    PetName,
    SavedPlace,
    ShortlistLog,
)

_FAVORITE_REACTIONS: Final[tuple[str, ...]] = (
    DigestReaction.RATE_5.value,
    DigestReaction.RATE_4.value,
)


class SunshineRepository:
    """Async data-access layer for digests, reactions, shortlists, notes, and saved places."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_digest(
        self,
        *,
        user_id: int,
        slot_id: str,
        base_word: str,
        display_word: str,
        word_source: str,
        html_text: str,
        weather_json: str,
    ) -> DailyDigest:
        """Persists a newly generated digest and returns the flushed ORM instance."""
        record = DailyDigest(
            user_id=user_id,
            digest_type=slot_id,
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

    async def record_delivery(
        self,
        *,
        digest_id: int,
        chat_id: int,
        message_id: int,
        is_admin: bool,
        lang: str,
    ) -> DigestDelivery:
        """Records a delivered Telegram message so shared reactions can update all chats."""
        delivery = DigestDelivery(
            digest_id=digest_id,
            chat_id=chat_id,
            message_id=message_id,
            is_admin=is_admin,
            lang=lang,
        )
        self._session.add(delivery)
        await self._session.flush()
        return delivery

    async def list_deliveries(self, digest_id: int) -> list[DigestDelivery]:
        """Returns all delivered Telegram messages associated with `digest_id`."""
        stmt = (
            select(DigestDelivery)
            .where(DigestDelivery.digest_id == digest_id)
            .order_by(DigestDelivery.id.asc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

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

    async def list_recent_digests(self, limit: int) -> list[DailyDigest]:
        """Returns the most recent shared digests ordered newest-first."""
        stmt = (
            select(DailyDigest)
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def list_digests_since(self, since_utc: datetime) -> list[DailyDigest]:
        """Returns all shared digests since a UTC cutoff for sampler state."""
        stmt = (
            select(DailyDigest)
            .where(DailyDigest.created_at >= since_utc)
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def list_favorites_page(
        self,
        *,
        offset: int,
        limit: int,
    ) -> tuple[list[DailyDigest], int]:
        """Returns paginated shared favorite digests (rated 4 or 5) and total count."""
        reaction_filter = DailyDigest.reaction.in_(_FAVORITE_REACTIONS)
        count_stmt = select(func.count()).select_from(DailyDigest).where(reaction_filter)
        total = int((await self._session.execute(count_stmt)).scalar_one())

        rows_stmt = (
            select(DailyDigest)
            .where(reaction_filter)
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
        now_utc: datetime | None = None,
        now_local_time: time | None = None,
    ) -> list[ContextNote]:
        """Returns undone, unexpired notes relevant to today or upcoming within `horizon_days`."""
        effective_now = now_utc if now_utc is not None else datetime.now(tz=UTC)
        min_date = ref_date
        max_date = ref_date + timedelta(days=horizon_days)
        stmt = (
            select(ContextNote)
            .where(
                ContextNote.is_done.is_(False),
                or_(
                    ContextNote.expires_at.is_(None),
                    ContextNote.expires_at >= effective_now,
                ),
                or_(
                    ContextNote.event_date.is_(None),
                    ContextNote.event_date.between(min_date, max_date),
                ),
            )
            .order_by(ContextNote.event_date.asc().nulls_last(), ContextNote.id.asc())
        )
        result = await self._session.execute(stmt)
        notes = list(result.scalars().all())
        if now_local_time is None:
            return notes
        return [
            note
            for note in notes
            if not (
                note.event_date == ref_date
                and note.event_time is not None
                and note.event_time < now_local_time
            )
        ]

    async def list_all_active_notes(self, *, limit: int = 20) -> list[ContextNote]:
        """Returns all active (undone) notes for admin inspection."""
        stmt = (
            select(ContextNote)
            .where(ContextNote.is_done.is_(False))
            .order_by(ContextNote.event_date.asc().nulls_last(), desc(ContextNote.id))
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_note_by_id(self, note_id: int) -> ContextNote | None:
        """Fetches a context note by primary key."""
        return await self._session.get(ContextNote, note_id)

    async def update_note(
        self,
        *,
        note_id: int,
        summary: str | None = None,
        event_date: date | None = None,
        event_time: time | None = None,
        update_date: bool = False,
        update_time: bool = False,
        expires_at: datetime | None = None,
        update_expires_at: bool = False,
    ) -> ContextNote | None:
        """Updates an active context note in place; returns None when missing or already done."""
        note = await self._session.get(ContextNote, note_id)
        if note is None or note.is_done:
            return None
        if summary is not None and summary.strip():
            note.summary = summary.strip()
        if update_date:
            note.event_date = event_date
        if update_time:
            note.event_time = event_time
        if update_expires_at:
            note.expires_at = expires_at
        await self._session.flush()
        return note

    async def mark_note_done(self, note_id: int) -> bool:
        """Marks a context note as completed; returns False when not found."""
        note = await self._session.get(ContextNote, note_id)
        if note is None:
            return False
        note.is_done = True
        await self._session.flush()
        return True

    async def list_places(self) -> list[SavedPlace]:
        """Returns all saved places ordered with the current location first."""
        stmt = select(SavedPlace).order_by(
            desc(SavedPlace.is_current),
            SavedPlace.sort_order.asc(),
            SavedPlace.id.asc(),
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_place_by_id(self, place_id: int) -> SavedPlace | None:
        """Fetches a saved place by primary key."""
        return await self._session.get(SavedPlace, place_id)

    async def add_place(
        self,
        *,
        name: str,
        query_city: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        is_current: bool = False,
    ) -> SavedPlace:
        """Adds a new saved place to PostgreSQL."""
        existing = await self.list_places()
        if is_current:
            await self._session.execute(update(SavedPlace).values(is_current=False))
        place = SavedPlace(
            name=name.strip(),
            query_city=query_city.strip() if query_city else None,
            lat=lat,
            lon=lon,
            is_current=is_current or not existing,
            sort_order=len(existing),
        )
        self._session.add(place)
        await self._session.flush()
        return place

    async def set_current_place(self, place_id: int) -> SavedPlace | None:
        """Atomically switches the active `is_current=True` focus location."""
        target = await self._session.get(SavedPlace, place_id)
        if target is None:
            return None
        await self._session.execute(update(SavedPlace).values(is_current=False))
        target.is_current = True
        await self._session.flush()
        return target

    async def delete_place(self, place_id: int) -> bool:
        """Deletes any existing saved place, promoting the next place if current was removed."""
        places = await self.list_places()
        target = next((p for p in places if p.id == place_id), None)
        if target is None:
            return False
        was_current = target.is_current
        await self._session.delete(target)
        await self._session.flush()
        if was_current:
            remaining = await self.list_places()
            if remaining:
                remaining[0].is_current = True
                await self._session.flush()
        return True


    async def get_today_rated_nickname(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> DailyDigest | None:
        """Returns today's morning nickname digest if rated 4 or 5, else None."""
        stmt = (
            select(DailyDigest)
            .where(
                DailyDigest.created_at >= start_utc,
                DailyDigest.created_at < end_utc,
                DailyDigest.base_word != "",
                DailyDigest.reaction.in_(_FAVORITE_REACTIONS),
            )
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_pet_name_by_lemma(self, word: str) -> PetName | None:
        """Fetches an active pet name by case-insensitive lemma."""
        lemma = word.strip().lower()
        stmt = (
            select(PetName)
            .where(PetName.lemma == lemma, PetName.is_active.is_(True))
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_active_pet_names(self) -> list[PetName]:
        """Returns all active user-curated pet names ordered alphabetically."""
        stmt = (
            select(PetName)
            .where(PetName.is_active.is_(True))
            .order_by(PetName.lemma.asc(), PetName.id.asc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def add_pet_name(
        self,
        *,
        word: str,
        added_by: int,
        source: str = "manual",
        gender: str = "unknown",
    ) -> tuple[PetName, bool]:
        """Adds or reactivates a pet name idempotently, returning `(record, created)`."""
        cleaned = word.strip()
        lemma = cleaned.lower()
        stmt = select(PetName).where(PetName.lemma == lemma).limit(1)
        existing = (await self._session.execute(stmt)).scalar_one_or_none()
        if existing is not None:
            existing.word = cleaned
            existing.is_active = True
            if gender != "unknown":
                existing.gender = gender
            await self._session.flush()
            return existing, False
        record = PetName(
            word=cleaned,
            lemma=lemma,
            added_by=added_by,
            source=source,
            gender=gender,
            is_active=True,
        )
        self._session.add(record)
        await self._session.flush()
        return record, True

    async def delete_pet_name(self, word: str) -> bool:
        """Deletes a pet name by case-insensitive lemma; returns False if not found."""
        lemma = word.strip().lower()
        stmt = select(PetName).where(PetName.lemma == lemma).limit(1)
        existing = (await self._session.execute(stmt)).scalar_one_or_none()
        if existing is None:
            return False
        await self._session.delete(existing)
        await self._session.flush()
        return True
