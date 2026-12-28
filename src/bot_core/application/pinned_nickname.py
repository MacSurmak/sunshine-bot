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
    - `clear(scope="all")` and `get_summary(today)` scan all `date:*` keys via `scan_iter`
      and automatically purge past `date:*` keys (`< today`) with zero hardcoded horizon.
    - Pure Redis persistence; zero LLM or database dependencies.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from typing import Final, cast

from redis.asyncio import Redis

_NEXT_KEY: Final[str] = "sunshine:pinned_nickname:next"
_DATE_KEY_PREFIX: Final[str] = "sunshine:pinned_nickname:date:"
_NEXT_TTL_SEC: Final[int] = 48 * 3600
_MIN_DATE_TTL_SEC: Final[int] = 48 * 3600
_SECONDS_PER_DAY: Final[int] = 24 * 3600


def _date_key(target_date: date) -> str:
    return f"{_DATE_KEY_PREFIX}{target_date.isoformat()}"


def _parse_date_key(raw_key: bytes | str) -> tuple[str, date | None]:
    key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
    suffix = key_str.removeprefix(_DATE_KEY_PREFIX)
    try:
        return key_str, date.fromisoformat(suffix)
    except ValueError:
        return key_str, None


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
        """Pins `word` for all digests scheduled on `target_date` with date-derived TTL."""
        cleaned = " ".join(word.split()).strip()
        if not cleaned:
            msg = "Pinned nickname must not be empty"
            raise ValueError(msg)
        today_utc = datetime.now(UTC).date()
        days_ahead = max(0, (target_date - today_utc).days)
        ttl_sec = max(_MIN_DATE_TTL_SEC, (days_ahead + 2) * _SECONDS_PER_DAY)
        await self._redis.set(_date_key(target_date), cleaned, ex=ttl_sec)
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

    async def _scan_date_keys(self) -> list[str]:
        keys: list[str] = []
        key_iter = cast(
            AsyncIterator[str | bytes],
            self._redis.scan_iter(match=f"{_DATE_KEY_PREFIX}*"),
        )
        async for raw_key in key_iter:
            key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else raw_key
            keys.append(key_str)
        return keys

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
            keys.extend(await self._scan_date_keys())
        if not keys:
            return 0
        deleted = await self._redis.delete(*keys)
        return int(deleted)

    async def get_summary(self, today: date) -> dict[str, str]:
        """Returns active pins (`next` and all dates >= `today`), pruning stale past `date:*` keys."""
        result: dict[str, str] = {}
        next_word = await self._read_next(consume=False)
        if next_word is not None:
            result["next"] = next_word

        stale_keys: list[str] = []
        active_dates: list[tuple[date, str]] = []
        for key_str in await self._scan_date_keys():
            _, parsed_day = _parse_date_key(key_str)
            if parsed_day is None or parsed_day < today:
                stale_keys.append(key_str)
                continue
            word = _decode_redis_text(await self._redis.get(key_str))
            if word is not None:
                active_dates.append((parsed_day, word))

        if stale_keys:
            await self._redis.delete(*stale_keys)

        for day, word in sorted(active_dates, key=lambda item: item[0]):
            result[day.isoformat()] = word
        return result
