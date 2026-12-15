"""Single internal Redis client manager and strict key-namespace registry.

Responsibility:
    Creates one `redis.asyncio.Redis` client for the internal Docker sidecar,
    builds the aiogram `RedisStorage` with explicit FSM TTLs, validates startup
    connectivity via `PING`, and enforces prefixed key namespaces.

Invariants:
    - Never stores bare numeric user IDs as Redis keys; every key carries an
      explicit namespace prefix (`fsm:`, `ui:screen:`, `flood:`, `cb_lock:`, etc.).
    - FSM keys always carry finite `state_ttl` and `data_ttl` to prevent unbounded growth.
    - Active UI screen IDs (`ui:screen:{chat_id}`) survive restarts via Redis AOF.

Dependencies:
    redis.asyncio, aiogram.fsm.storage.redis, bot_core.config.settings,
    bot_core.domain.exceptions.

Extension Point:
    Add new namespace builders on `RedisKeys` for feature caches or distributed locks.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from aiogram.fsm.storage.base import DefaultKeyBuilder
from aiogram.fsm.storage.redis import RedisStorage
from redis.asyncio import Redis
from redis.exceptions import RedisError

from bot_core.config.settings import RedisSettings
from bot_core.domain.exceptions import StartupValidationError

_FSM_PREFIX: Final[str] = "fsm"


class RedisKeys:
    """Canonical prefixed key builders preventing namespace collisions in Redis."""

    @staticmethod
    def active_screen(chat_id: int) -> str:
        """Returns the AOF-persisted key holding the active interactive screen message ID."""
        return f"ui:screen:{chat_id}"

    @staticmethod
    def callback_lock(user_id: int) -> str:
        """Returns the double-click lock key for CallbackQuery throttling."""
        return f"cb_lock:{user_id}"

    @staticmethod
    def flood_counter(user_id: int) -> str:
        """Returns the message flood escalation counter key."""
        return f"flood:{user_id}"

    @staticmethod
    def flood_warning(user_id: int) -> str:
        """Returns the cooldown key preventing duplicate flood warnings."""
        return f"flood_warn:{user_id}"

    @staticmethod
    def last_seen_debounce(telegram_id: int) -> str:
        """Returns the debounce key throttling `last_seen_at` DB writes."""
        return f"last_seen:{telegram_id}"

    @staticmethod
    def error_alert_debounce(error_signature: str) -> str:
        """Returns the debounce key throttling repeated admin error alerts."""
        return f"err_alert:{error_signature}"


class RedisManager:
    """Owns the single internal async Redis connection and aiogram FSM storage."""

    def __init__(self, redis_url: str, redis_settings: RedisSettings) -> None:
        """Initializes the async Redis client and bound aiogram RedisStorage."""
        self._client: Redis = Redis.from_url(redis_url, decode_responses=True)
        self._storage: RedisStorage = RedisStorage(
            redis=self._client,
            key_builder=DefaultKeyBuilder(prefix=_FSM_PREFIX, with_destiny=True),
            state_ttl=timedelta(seconds=redis_settings.fsm_state_ttl_sec),
            data_ttl=timedelta(seconds=redis_settings.fsm_data_ttl_sec),
        )

    @property
    def client(self) -> Redis:
        """Returns the shared `redis.asyncio.Redis` client."""
        return self._client

    @property
    def fsm_storage(self) -> RedisStorage:
        """Returns the aiogram `RedisStorage` sharing the same Redis client."""
        return self._storage

    async def verify_connectivity(self) -> None:
        """Verifies Redis availability with PING or raises StartupValidationError."""
        try:
            pong = await self._client.ping()
            if not pong:
                msg = "Redis PING returned falsy response"
                raise StartupValidationError(msg)
        except RedisError as exc:
            msg = f"Redis connectivity check failed: {exc}"
            raise StartupValidationError(msg) from exc

    async def close(self) -> None:
        """Gracefully closes the Redis connection pool."""
        await self._client.aclose()
