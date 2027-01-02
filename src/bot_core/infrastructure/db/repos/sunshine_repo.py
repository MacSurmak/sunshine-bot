"""Repository for sunshine-bot digests, recipe features, custom words, notes, and places.

Responsibility:
    Encapsulates all SQLAlchemy 2.x async queries for `DailyDigest`, `DigestFeature`,
    `DigestDelivery`, `WordOverride`, `ShortlistLog`, `ContextNote`, and `SavedPlace`
    using the request-scoped or job-scoped `AsyncSession`.

Invariants:
    - Never opens its own engine or session; strictly reuses the injected `AsyncSession`.
    - All timestamps are persisted and queried in UTC.
    - `set_current_place` atomically guarantees strictly ONE `SavedPlace.is_current=True`.
    - All digest recipes live in `digest_features` and inherit `daily_digests.reaction` via JOIN.

Dependencies:
    collections.abc, datetime, json, sqlalchemy, bot_core.domain.sunshine.

Extension Point:
    Add new domain repository queries as explicit typed methods here.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from sqlalchemy import desc, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.domain.formatting import JsonValue
from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestDelivery,
    DigestFeature,
    DigestReaction,
    SavedPlace,
    ShortlistLog,
    WordOverride,
    WordOverrideStatus,
)

_MAX_PARAM_VALUE_LEN: Final[int] = 255
_NICKNAME_MODIFIER_ID: Final[str] = "nickname"


class SunshineRepository:
    """Async data-access layer for digests, recipe features, custom words, notes, and places."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_digest(
        self,
        *,
        slot_id: str,
        html_text: str,
        features: Sequence[tuple[str, str, str]] = (),
    ) -> DailyDigest:
        """Persists a newly generated digest along with its normalized `DigestFeature` recipe."""
        record = DailyDigest(
            digest_type=slot_id,
            html_text=html_text,
        )
        self._session.add(record)
        await self._session.flush()

        seen: set[tuple[str, str, str]] = set()
        for mod_id, param_key, param_value in features:
            m = mod_id.strip()
            k = param_key.strip()
            v = param_value.strip()[:_MAX_PARAM_VALUE_LEN]
            if not m or not k or not v:
                continue
            triple = (m, k, v)
            if triple in seen:
                continue
            seen.add(triple)
            self._session.add(
                DigestFeature(
                    digest_id=record.id,
                    modifier_id=m,
                    param_key=k,
                    param_value=v,
                )
            )
        if seen:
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
    ) -> DailyDigest | None:
        """Updates the unified `-1 / 0 / 1` reaction on a delivered digest."""
        digest = await self._session.get(DailyDigest, digest_id)
        if digest is None:
            return None
        digest.reaction = int(reaction)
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

    async def list_recent_digests_with_words(
        self,
        limit: int,
    ) -> list[tuple[DailyDigest, str]]:
        """Returns recent digests paired with their recipe nickname word (empty if absent)."""
        digests = await self.list_recent_digests(limit)
        if not digests:
            return []
        digest_ids = [d.id for d in digests]
        stmt = select(
            DigestFeature.digest_id,
            DigestFeature.param_key,
            DigestFeature.param_value,
        ).where(
            DigestFeature.digest_id.in_(digest_ids),
            DigestFeature.modifier_id == _NICKNAME_MODIFIER_ID,
            DigestFeature.param_key.in_(("display_word", "word")),
        )
        rows = (await self._session.execute(stmt)).all()
        display_by_id: dict[int, str] = {}
        word_by_id: dict[int, str] = {}
        for d_id, key, val in rows:
            if key == "display_word":
                display_by_id[int(d_id)] = str(val)
            elif key == "word":
                word_by_id[int(d_id)] = str(val)
        return [
            (d, display_by_id.get(d.id) or word_by_id.get(d.id, ""))
            for d in digests
        ]

    async def list_digest_feature_rows(
        self,
    ) -> list[tuple[int, str, str, str, int | None]]:
        """Returns all `(digest_id, modifier_id, param_key, param_value, reaction)` newest-first."""
        stmt = (
            select(
                DigestFeature.digest_id,
                DigestFeature.modifier_id,
                DigestFeature.param_key,
                DigestFeature.param_value,
                DailyDigest.reaction,
            )
            .join(DailyDigest, DailyDigest.id == DigestFeature.digest_id)
            .order_by(
                desc(DailyDigest.created_at),
                desc(DailyDigest.id),
                DigestFeature.id.asc(),
            )
        )
        rows = (await self._session.execute(stmt)).all()
        return [
            (int(d_id), str(mod_id), str(key), str(val), int(rx) if rx is not None else None)
            for d_id, mod_id, key, val, rx in rows
        ]

    async def list_digest_nicknames_since(
        self,
        since_utc: datetime,
    ) -> list[tuple[str, int | None, datetime]]:
        """Returns `(word_lemma, reaction, created_at)` for digests with nicknames since cutoff."""
        stmt = (
            select(
                DigestFeature.param_value,
                DailyDigest.reaction,
                DailyDigest.created_at,
            )
            .join(DailyDigest, DailyDigest.id == DigestFeature.digest_id)
            .where(
                DailyDigest.created_at >= since_utc,
                DigestFeature.modifier_id == _NICKNAME_MODIFIER_ID,
                DigestFeature.param_key == "word",
            )
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
        )
        rows = (await self._session.execute(stmt)).all()
        return [
            (str(word).strip().lower(), int(rx) if rx is not None else None, created_at)
            for word, rx, created_at in rows
            if str(word).strip()
        ]

    async def list_rated_digest_words(self) -> list[tuple[str, int]]:
        """Returns all `(word_lemma, reaction)` pairs from rated digests (`reaction IS NOT NULL`)."""
        stmt = (
            select(DigestFeature.param_value, DailyDigest.reaction)
            .join(DailyDigest, DailyDigest.id == DigestFeature.digest_id)
            .where(
                DailyDigest.reaction.is_not(None),
                DigestFeature.modifier_id == _NICKNAME_MODIFIER_ID,
                DigestFeature.param_key == "word",
            )
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
        )
        rows = (await self._session.execute(stmt)).all()
        return [
            (str(word).strip().lower(), int(rx))
            for word, rx in rows
            if str(word).strip() and rx is not None
        ]

    async def get_today_primary_nickname(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[str, str, int | None] | None:
        """Returns `(word, display_word, reaction)` of today's first digest with a nickname."""
        stmt = (
            select(
                DailyDigest.id,
                DigestFeature.param_value,
                DailyDigest.reaction,
            )
            .join(DigestFeature, DigestFeature.digest_id == DailyDigest.id)
            .where(
                DailyDigest.created_at >= start_utc,
                DailyDigest.created_at < end_utc,
                DigestFeature.modifier_id == _NICKNAME_MODIFIER_ID,
                DigestFeature.param_key == "word",
            )
            .order_by(DailyDigest.created_at.asc(), DailyDigest.id.asc())
            .limit(1)
        )
        row = (await self._session.execute(stmt)).first()
        if row is None:
            return None
        digest_id, raw_word, raw_rx = row
        base_word = str(raw_word).strip().lower()
        if not base_word:
            return None
        disp_stmt = (
            select(DigestFeature.param_value)
            .where(
                DigestFeature.digest_id == int(digest_id),
                DigestFeature.modifier_id == _NICKNAME_MODIFIER_ID,
                DigestFeature.param_key == "display_word",
            )
            .limit(1)
        )
        raw_disp = (await self._session.execute(disp_stmt)).scalar_one_or_none()
        display_word = str(raw_disp).strip().lower() if raw_disp and str(raw_disp).strip() else base_word
        return (base_word, display_word, int(raw_rx) if raw_rx is not None else None)

    async def get_last_digest_word(self) -> str | None:
        """Returns the lowercase nickname lemma of the most recent digest carrying one."""
        stmt = (
            select(DigestFeature.param_value)
            .join(DailyDigest, DailyDigest.id == DigestFeature.digest_id)
            .where(
                DigestFeature.modifier_id == _NICKNAME_MODIFIER_ID,
                DigestFeature.param_key == "word",
            )
            .order_by(desc(DailyDigest.created_at), desc(DailyDigest.id))
            .limit(1)
        )
        raw = (await self._session.execute(stmt)).scalar_one_or_none()
        if raw is None:
            return None
        cleaned = str(raw).strip().lower()
        return cleaned if cleaned else None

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
            parsed: JsonValue = json.loads(raw_json)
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

    async def get_word_override(self, word: str) -> WordOverride | None:
        """Fetches a `WordOverride` record by case-insensitive lemma."""
        lemma = word.strip().lower()
        stmt = select(WordOverride).where(WordOverride.lemma == lemma).limit(1)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_word_overrides(
        self,
        *,
        status: WordOverrideStatus | None = None,
    ) -> list[WordOverride]:
        """Returns `WordOverride` records ordered with favorites first, then lemma ASC."""
        stmt = select(WordOverride)
        if status is not None:
            stmt = stmt.where(WordOverride.status == status.value)
        stmt = stmt.order_by(desc(WordOverride.status), WordOverride.lemma.asc(), WordOverride.id.asc())
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def upsert_word_override(
        self,
        *,
        word: str,
        status: WordOverrideStatus = WordOverrideStatus.FAVORITE,
        gender: str = "unknown",
        lemma: str | None = None,
    ) -> tuple[WordOverride, bool]:
        """Inserts or updates a `WordOverride` (`favorite` or `blocked`), returning `(record, created)`."""
        cleaned = word.strip()
        resolved_lemma = (
            lemma.strip().lower() if lemma is not None and lemma.strip() else cleaned.lower()
        )
        stmt = select(WordOverride).where(WordOverride.lemma == resolved_lemma).limit(1)
        existing = (await self._session.execute(stmt)).scalar_one_or_none()
        if existing is not None:
            existing.word = cleaned
            existing.status = status.value
            if gender != "unknown":
                existing.gender = gender
            await self._session.flush()
            return existing, False
        record = WordOverride(
            word=cleaned,
            lemma=resolved_lemma,
            gender=gender,
            status=status.value,
        )
        self._session.add(record)
        await self._session.flush()
        return record, True

    async def delete_word_override(self, word: str) -> bool:
        """Deletes a `WordOverride` by case-insensitive lemma; returns False if not found."""
        lemma = word.strip().lower()
        stmt = select(WordOverride).where(WordOverride.lemma == lemma).limit(1)
        existing = (await self._session.execute(stmt)).scalar_one_or_none()
        if existing is None:
            return False
        await self._session.delete(existing)
        await self._session.flush()
        return True
