"""Repository for sunshine-bot digests, shortlist cooldowns, context notes, and saved places.

Responsibility:
    Encapsulates all SQLAlchemy 2.x async queries for `DailyDigest`, `ShortlistLog`,
    `ContextNote`, and `SavedPlace` using the request-scoped or job-scoped `AsyncSession`.

Invariants:
    - Never opens its own engine or session; strictly reuses the injected `AsyncSession`.
    - All timestamps are persisted and queried in UTC.
    - `set_current_place` atomically guarantees strictly ONE `SavedPlace.is_current=True`.

Dependencies:
    datetime, json, sqlalchemy, bot_core.config.settings, bot_core.domain.sunshine.

Extension Point:
    Add Phase 2/3 queries (e.g. Immich photo memory history) as new methods here.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from sqlalchemy import desc, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.config.settings import WeatherSettings
from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestReaction,
    DigestType,
    SavedPlace,
    ShortlistLog,
)

_FAVORITE_REACTIONS: Final[tuple[str, ...]] = (
    DigestReaction.HEART.value,
    DigestReaction.LAUGH.value,
)


class SunshineRepository:
    """Async data-access layer for digests, reactions, shortlists, notes, and saved places."""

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

    async def ensure_default_places(self, weather_cfg: WeatherSettings) -> list[SavedPlace]:
        """Seeds initial saved places from config once if the DB table is empty."""
        existing = await self.list_places()
        if existing:
            return existing

        home_name = (
            "Воробьёвы горы"
            if weather_cfg.home.label.strip().lower() in {"гз мгу", "мгу"}
            else weather_cfg.home.label
        )
        seeded: list[SavedPlace] = [
            SavedPlace(
                name=home_name,
                query_city=None,
                lat=weather_cfg.home.lat,
                lon=weather_cfg.home.lon,
                is_current=True,
                sort_order=0,
            )
        ]
        for idx, city in enumerate(weather_cfg.extra_cities, start=1):
            seeded.append(
                SavedPlace(
                    name=city.label,
                    query_city=city.query,
                    lat=None,
                    lon=None,
                    is_current=False,
                    sort_order=idx,
                )
            )
        self._session.add_all(seeded)
        await self._session.flush()
        return await self.list_places()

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
        """Deletes a saved place unless it is the last remaining place."""
        places = await self.list_places()
        if len(places) <= 1:
            return False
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
