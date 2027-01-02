"""Asynchronous Alembic migration environment bound to bot_core Settings and Base.

Responsibility:
    Runs schema migrations online (async SQLAlchemy engine) or offline using
    the canonical `resolve_db_dsn()` helper and `Base.metadata` from
    `bot_core.domain.models` and `bot_core.domain.sunshine`.

Invariants:
    - Never uses `Base.metadata.create_all`; all schema evolution passes through Alembic.
    - Shares the exact same `resolve_db_dsn()` SSOT logic as `bot_core.config.settings`.

Dependencies:
    alembic, sqlalchemy, asyncio, os, typing, bot_core.config.settings,
    bot_core.domain.models, bot_core.domain.sunshine, bot_core.domain.base.

Extension Point:
    Import any new domain model classes here so `alembic revision --autogenerate`
    discovers their tables automatically.
"""

from __future__ import annotations

import asyncio
import os
from typing import Final

from alembic import context
from alembic.config import Config
from sqlalchemy import MetaData, pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from bot_core.config.settings import resolve_db_dsn
from bot_core.domain.base import Base
from bot_core.domain.models import Invite, User
from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestDelivery,
    DigestFeature,
    SavedPlace,
    ShortlistLog,
    WordOverride,
)

__all__: Final[tuple[str, ...]] = (
    "ContextNote",
    "DailyDigest",
    "DigestDelivery",
    "DigestFeature",
    "Invite",
    "SavedPlace",
    "ShortlistLog",
    "User",
    "WordOverride",
    "config",
    "target_metadata",
)

config: Final[Config] = context.config
target_metadata: Final[MetaData] = Base.metadata


def _get_dsn() -> str:
    """Resolves the database DSN via the shared bot_core SSOT resolver."""
    return resolve_db_dsn(os.environ)


def run_migrations_offline() -> None:
    """Run migrations in offline SQL generation mode."""
    context.configure(
        url=_get_dsn(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection: Connection) -> None:
    """Executes migrations synchronously inside an async connection wrapper."""
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Creates an async engine and executes online migrations."""
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _get_dsn()
    connectable = async_engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(_do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    """Entrypoint for online migration execution."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
