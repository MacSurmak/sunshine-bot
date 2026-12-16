"""Shared pytest-asyncio fixtures for database, fake Redis, Settings, and Lexicon.

Responsibility:
    Provides deterministic, zero-network test doubles (in-memory SQLite async engine,
    fakeredis async client, validated Settings, and LexiconRegistry) so the entire
    template test suite runs offline in milliseconds.

Invariants:
    - Each test receives an isolated fresh in-memory database and Redis instance.

Dependencies:
    pathlib, typing, pytest, pytest_asyncio, fakeredis, bot_core.*.

Extension Point:
    Add domain model fixtures here when extending the template with business features.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Final

import fakeredis.aioredis
import pytest
import pytest_asyncio
from redis.asyncio import Redis

from bot_core.config.settings import Settings, load_settings
from bot_core.domain.base import Base
from bot_core.domain.models import Invite, User
from bot_core.domain.sunshine import ContextNote, DailyDigest, ShortlistLog
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.lexicon.loader import LexiconRegistry, load_lexicon

__all__: Final[tuple[str, ...]] = ("PROJECT_ROOT", "ContextNote", "DailyDigest", "Invite", "ShortlistLog", "User")

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent


@pytest.fixture
def test_settings() -> Settings:
    """Loads validated Settings from `config.example.yaml` with test env secrets."""
    return load_settings(
        config_path=PROJECT_ROOT / "config.example.yaml",
        env={
            "BOT_TOKEN": "123456:TEST_TOKEN_VALUE",
            "REDIS_URL": "redis://localhost:6379/0",
            "OPENWEATHER_API_KEY": "test_owm_key",
            "LLM_API_KEY": "sk-test_llm_key",
        },
        db_dsn_override="sqlite+aiosqlite:///:memory:",
    )


@pytest.fixture
def test_lexicon(test_settings: Settings) -> LexiconRegistry:
    """Loads and validates the repository's RU/EN YAML locales."""
    return load_lexicon(
        PROJECT_ROOT / "locales",
        languages=test_settings.telegram.supported_languages,
        default_language=test_settings.telegram.default_language,
    )


@pytest_asyncio.fixture
async def db_manager(test_settings: Settings) -> AsyncIterator[DatabaseManager]:
    """Creates an isolated in-memory async SQLite DatabaseManager with core tables."""
    manager = DatabaseManager("sqlite+aiosqlite:///:memory:", test_settings.database)
    async with manager.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield manager
    finally:
        await manager.dispose()


@pytest_asyncio.fixture
async def fake_redis() -> AsyncIterator[Redis]:
    """Provides an isolated async fakeredis client."""
    client: Redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    try:
        yield client
    finally:
        await client.aclose()
