"""Adversarial tests for BroadcastService resilience and Settings fail-fast validation.

Responsibility:
    Verifies:
    1. `BroadcastService` handles mixed delivery outcomes in a single run:
       clean delivery, `TelegramRetryAfter` backoff retry, `TelegramForbiddenError`
       marking `user.is_active = False` in PostgreSQL, and `TelegramAPIError`
       counted as failed without aborting remaining recipients.
    2. `load_settings` fails fast with `StartupValidationError` on missing secrets,
       missing `TELEGRAM_API_ID`/`HASH` when `use_local_api: true`, or invalid
       `DB_PORT`, and accepts optional `ENCRYPTION_KEY` and `WEBHOOK_SECRET`.
    3. `resolve_db_dsn` builds a URL-escaped asyncpg DSN from the 5 uniform
       `DB_*` environment variables and fails fast if any field is missing.

Invariants:
    - Zero real network calls; uses in-memory SQLite and mocked Bot.

Dependencies:
    pathlib, typing, unittest.mock, cryptography.fernet, pytest, aiogram, bot_core.*.

Extension Point:
    Add tests for new config sections whenever `Settings` is extended.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramForbiddenError,
    TelegramRetryAfter,
)
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message
from cryptography.fernet import Fernet

from bot_core.application.broadcast import BroadcastService
from bot_core.config.settings import load_settings, resolve_db_dsn
from bot_core.domain.enums import UserRole
from bot_core.domain.exceptions import StartupValidationError
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.user_repo import UserRepository

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

_UID_OK: Final[int] = 11
_UID_RETRY: Final[int] = 12
_UID_BLOCKED: Final[int] = 13
_UID_ERROR: Final[int] = 14
_EXPECTED_DELIVERED: Final[int] = 2


class _FakeBroadcastTransport:
    """Deterministic fake Bot.send_message transport covering all 4 Telegram outcomes."""

    def __init__(self) -> None:
        """Initializes retry tracking state without nonlocal."""
        self.retried_once = False

    async def send(self, *, chat_id: int, text: str) -> Message:
        """Simulates ok, RetryAfter, Forbidden, and APIError outcomes."""
        _ = text
        if chat_id == _UID_OK:
            return Message(
                message_id=1,
                date=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
                chat=Chat(id=chat_id, type="private"),
                text="ok",
            )
        if chat_id == _UID_RETRY:
            if not self.retried_once:
                self.retried_once = True
                raise TelegramRetryAfter(
                    method=SendMessage(chat_id=chat_id, text="msg"),
                    message="Too Many Requests",
                    retry_after=0,
                )
            return Message(
                message_id=2,
                date=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
                chat=Chat(id=chat_id, type="private"),
                text="ok",
            )
        if chat_id == _UID_BLOCKED:
            raise TelegramForbiddenError(
                method=SendMessage(chat_id=chat_id, text="msg"),
                message="Forbidden: bot was blocked by the user",
            )
        raise TelegramAPIError(
            method=SendMessage(chat_id=chat_id, text="msg"),
            message="Internal Server Error",
        )


@pytest.mark.asyncio
async def test_broadcast_service_handles_mixed_outcomes(
    db_manager: DatabaseManager,
) -> None:
    """Handles ok, RetryAfter retry, Forbidden deactivation, and API errors in one run."""
    async with db_manager.session() as session:
        repo = UserRepository(session)
        for uid in (_UID_OK, _UID_RETRY, _UID_BLOCKED, _UID_ERROR):
            await repo.create(
                telegram_id=uid,
                username=f"u{uid}",
                full_name=f"User {uid}",
                role=UserRole.USER,
                lang="ru",
                is_authorized=True,
            )
        await session.commit()

    transport = _FakeBroadcastTransport()
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_message = AsyncMock(side_effect=transport.send)

    service = BroadcastService(
        bot=mock_bot,
        session_factory=db_manager.session_factory,
    )
    report = await service.run("Announcement!")

    assert report.sent == _EXPECTED_DELIVERED
    assert report.blocked == 1
    assert report.failed == 1

    async with db_manager.session() as session:
        blocked_user = await UserRepository(session).get_by_telegram_id(_UID_BLOCKED)
        ok_user = await UserRepository(session).get_by_telegram_id(_UID_OK)
        assert blocked_user is not None
        assert blocked_user.is_active is False
        assert ok_user is not None
        assert ok_user.is_active is True


def test_load_settings_fails_fast_on_missing_token_and_local_api_creds(tmp_path: Path) -> None:
    """Missing BOT_TOKEN or missing TELEGRAM_API_* when use_local_api=true fails fast."""
    base_db_env = {
        "DB_HOST": "postgres",
        "DB_PORT": "5432",
        "DB_NAME": "bot_db",
        "DB_USER": "bot_user",
        "DB_PASSWORD": "secret",
        "REDIS_URL": "redis://localhost:6379/0",
        "OPENWEATHER_API_KEY": "test_owm_key",
        "LLM_API_KEY": "sk-test_llm_key",
    }
    with pytest.raises(StartupValidationError):
        load_settings(config_path=PROJECT_ROOT / "config.example.yaml", env=base_db_env)

    local_api_cfg = tmp_path / "local_api_config.yaml"
    local_api_cfg.write_text(
        (PROJECT_ROOT / "config.example.yaml")
        .read_text(encoding="utf-8")
        .replace("use_local_api: false", "use_local_api: true"),
        encoding="utf-8",
    )
    with pytest.raises(StartupValidationError):
        load_settings(
            config_path=local_api_cfg,
            env={**base_db_env, "BOT_TOKEN": "123:ABC"},
        )

    loaded_local = load_settings(
        config_path=local_api_cfg,
        env={
            **base_db_env,
            "BOT_TOKEN": "123:ABC",
            "TELEGRAM_API_ID": "123456",
            "TELEGRAM_API_HASH": "abcdef0123456789",
        },
    )
    assert loaded_local.telegram.use_local_api is True
    assert loaded_local.telegram.local_api_url == "http://telegram-bot-api:8081"


def test_load_settings_accepts_optional_encryption_key_and_webhook_secret() -> None:
    """ENCRYPTION_KEY and WEBHOOK_SECRET are None when omitted and SecretStr when set."""
    base_env = {
        "BOT_TOKEN": "123:ABC",
        "DB_HOST": "postgres",
        "DB_PORT": "5432",
        "DB_NAME": "bot_db",
        "DB_USER": "bot_user",
        "DB_PASSWORD": "secret",
        "REDIS_URL": "redis://localhost:6379/0",
        "OPENWEATHER_API_KEY": "test_owm_key",
        "LLM_API_KEY": "sk-test_llm_key",
    }
    without_optional = load_settings(
        config_path=PROJECT_ROOT / "config.example.yaml",
        env=base_env,
    )
    assert without_optional.secrets.encryption_key is None
    assert without_optional.secrets.webhook_secret is None

    valid_key = Fernet.generate_key().decode("ascii")
    with_optional = load_settings(
        config_path=PROJECT_ROOT / "config.example.yaml",
        env={
            **base_env,
            "ENCRYPTION_KEY": valid_key,
            "WEBHOOK_SECRET": "super-secret-webhook-token",
        },
    )
    assert with_optional.secrets.encryption_key is not None
    assert with_optional.secrets.encryption_key.get_secret_value() == valid_key
    assert with_optional.secrets.webhook_secret is not None
    assert with_optional.secrets.webhook_secret.get_secret_value() == "super-secret-webhook-token"


def test_resolve_db_dsn_uniform_fields_and_url_escaping() -> None:
    """Builds URL-escaped DSN from the 5 uniform DB_* fields and fails fast on missing/bad port."""
    built = resolve_db_dsn(
        {
            "DB_HOST": "192.168.10.104",
            "DB_PORT": "5432",
            "DB_NAME": "bot_db",
            "DB_USER": "bot_user",
            "DB_PASSWORD": "p@ss:w/rd#1",
        }
    )
    assert built == "postgresql+asyncpg://bot_user:p%40ss%3Aw%2Frd%231@192.168.10.104:5432/bot_db"

    with pytest.raises(StartupValidationError):
        resolve_db_dsn({})

    with pytest.raises(StartupValidationError):
        resolve_db_dsn(
            {
                "DB_HOST": "postgres",
                "DB_PORT": "not_a_port",
                "DB_NAME": "bot_db",
                "DB_USER": "bot_user",
                "DB_PASSWORD": "secret",
            }
        )
