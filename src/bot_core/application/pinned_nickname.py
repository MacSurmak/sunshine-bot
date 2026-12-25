"""Redis-backed pinned nickname overrides for upcoming digests or specific dates.

Responsibility:
    Allows administrators (via natural-language chat agent) to force a specific
    nickname either for the very next digest (`scope="next"`) or for all digests
    on a specific calendar date (e.g. tomorrow).

Invariants:
    - `next` override is consumed atomically on production read (`consume_next=True`),
      and read non-destructively in dry-run tests (`consume_next=False`).
    - `date` overrides remain active for the entire target date (morning + daytime/evening)
      and expire automatically via Redis TTL.
    - Pure Redis persistence; zero LLM or database dependencies.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Final

from redis.asyncio import Redis

_NEXT_KEY: Final[str] = "sunshine:pinned_nickname:next"
_DATE_KEY_PREFIX: Final[str] = "sunshine:pinned_nickname:date:"
_LAST_PET_NAME_KEY: Final[str] = "sunshine:last_pet_name"
_NEXT_TTL_SEC: Final[int] = 48 * 3600
_DATE_TTL_SEC: Final[int] = 14 * 24 * 3600
_SUMMARY_HORIZON_DAYS: Final[int] = 7


def _date_key(target_date: date) -> str:
    return f"{_DATE_KEY_PREFIX}{target_date.isoformat()}"


def _decode_redis_text(raw: bytes | str | None) -> str | None:
    if not raw:
        return None
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    cleaned = text.strip()
    return cleaned if cleaned else None


class PinnedNicknameStore:
    """Stores one-shot (`next`) and date-scoped pinned nicknames in Redis."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def pin_next(self, word: str) -> str:
        """Pins `word` for the very next digest (consumed once on production run)."""
        cleaned = " ".join(word.split()).strip()
        if not cleaned:
            msg = "Pinned nickname must not be empty"
            raise ValueError(msg)
        await self._redis.set(_NEXT_KEY, cleaned, ex=_NEXT_TTL_SEC)
        return cleaned

    async def pin_for_date(self, target_date: date, word: str) -> str:
        """Pins `word` for all digests scheduled on `target_date`."""
        cleaned = " ".join(word.split()).strip()
        if not cleaned:
            msg = "Pinned nickname must not be empty"
            raise ValueError(msg)
        await self._redis.set(_date_key(target_date), cleaned, ex=_DATE_TTL_SEC)
        return cleaned

    async def _read_next(self, *, consume: bool) -> str | None:
        raw = await self._redis.get(_NEXT_KEY)
        word = _decode_redis_text(raw)
        if word is None:
            return None
        if consume:
            await self._redis.delete(_NEXT_KEY)
        return word

    async def get_for_date(self, target_date: date) -> str | None:
        """Reads the date-scoped pinned nickname without deleting it."""
        raw = await self._redis.get(_date_key(target_date))
        return _decode_redis_text(raw)

    async def resolve_for_digest(
        self,
        target_date: date,
        *,
        consume_next: bool = True,
    ) -> str | None:
        """Resolves any active pinned nickname (`next` takes precedence over `target_date`)."""
        next_word = await self._read_next(consume=consume_next)
        if next_word is not None:
            return next_word
        return await self.get_for_date(target_date)

    async def clear(
        self,
        *,
        scope: str,
        today: date,
        target_date: date | None = None,
    ) -> int:
        """Clears pinned nickname(s) for the requested scope and returns deleted key count."""
        keys: list[str] = []
        if scope == "next":
            keys.append(_NEXT_KEY)
        elif scope == "today":
            keys.append(_date_key(today))
        elif scope == "tomorrow":
            keys.append(_date_key(today + timedelta(days=1)))
        elif scope == "date" and target_date is not None:
            keys.append(_date_key(target_date))
        elif scope == "all":
            keys.append(_NEXT_KEY)
            for offset in range(_SUMMARY_HORIZON_DAYS):
                keys.append(_date_key(today + timedelta(days=offset)))
        if not keys:
            return 0
        deleted = await self._redis.delete(*keys)
        return int(deleted)

    async def get_last_pet_name(self) -> str | None:
        """Returns the lowercase lemma of the most recently used pet name, or None."""
        raw = await self._redis.get(_LAST_PET_NAME_KEY)
        word = _decode_redis_text(raw)
        return word.lower() if word is not None else None

    async def set_last_pet_name(self, lemma: str) -> None:
        """Records the most recently used pet name lemma to avoid back-to-back repeats."""
        cleaned = lemma.strip().lower()
        if cleaned:
            await self._redis.set(_LAST_PET_NAME_KEY, cleaned, ex=_NEXT_TTL_SEC)

    async def get_summary(self, today: date) -> dict[str, str]:
        """Returns a human-readable map of active pins (`next` and upcoming 7 days)."""
        result: dict[str, str] = {}
        next_word = await self._read_next(consume=False)
        if next_word is not None:
            result["next"] = next_word
        for offset in range(_SUMMARY_HORIZON_DAYS):
            day = today + timedelta(days=offset)
            word = await self.get_for_date(day)
            if word is not None:
                result[day.isoformat()] = word
        return result
