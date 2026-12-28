"""Internal Redis client and key-namespace helpers.

Responsibility:
    Exposes RedisManager and canonical key-prefix builders for FSM, throttling,
    user caching, and admin error alert debouncing.

Invariants:
    - Single shared async Redis client per process; zero duplicate pools.

Dependencies:
    bot_core.infrastructure.redis.client.

Extension Point:
    Add new key helper methods to `RedisKeys` for domain-specific caching.
"""

from typing import Final

from bot_core.infrastructure.redis.client import RedisKeys, RedisManager

__all__: Final[tuple[str, ...]] = ("RedisKeys", "RedisManager")
