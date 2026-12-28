"""Async SQLAlchemy 2.x engine and session factory lifecycle manager.

Responsibility:
    Encapsulates `AsyncEngine` creation, pool configuration (automatically adapting
    for SQLite vs PostgreSQL DSNs), startup connectivity checks, and clean shutdown.

Invariants:
    - Zero module-level mutable engine singletons; instantiated once in `main.py` and
      passed explicitly via dependency injection.
    - `verify_connectivity()` executes `SELECT 1` fail-fast before polling/webhook starts.

Dependencies:
    sqlalchemy, bot_core.config.settings, bot_core.domain.exceptions.

Extension Point:
    Use `db_manager.session_factory` in middlewares, schedulers, and background workers.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from bot_core.config.settings import DatabaseSettings
from bot_core.domain.exceptions import StartupValidationError


class DatabaseManager:
    """Manages SQLAlchemy async engine, connection pool, and transactional sessions."""

    def __init__(self, dsn: str, db_settings: DatabaseSettings) -> None:
        """Initializes async engine using PostgreSQL pooling or SQLite defaults.

        Args:
            dsn: Full async SQLAlchemy DSN (e.g. postgresql+asyncpg:// or sqlite+aiosqlite://).
            db_settings: Validated pool configuration parameters.
        """
        if dsn.startswith("sqlite"):
            self._engine: AsyncEngine = create_async_engine(
                dsn,
                echo=db_settings.echo_sql,
            )
        else:
            self._engine = create_async_engine(
                dsn,
                echo=db_settings.echo_sql,
                pool_pre_ping=True,
                pool_size=db_settings.pool_size,
                max_overflow=db_settings.max_overflow,
                pool_timeout=db_settings.pool_timeout_sec,
                pool_recycle=db_settings.pool_recycle_sec,
            )

        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
            autoflush=False,
        )

    @property
    def engine(self) -> AsyncEngine:
        """Returns the underlying SQLAlchemy AsyncEngine."""
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Returns the bound async_sessionmaker for middlewares and services."""
        return self._session_factory

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession]:
        """Yields a managed AsyncSession context."""
        async with self._session_factory() as db_session:
            yield db_session

    async def verify_connectivity(self) -> None:
        """Verifies database reachability with `SELECT 1` or raises StartupValidationError."""
        try:
            async with self._engine.connect() as conn:
                result = await conn.scalar(text("SELECT 1"))
                if result != 1:
                    msg = f"Unexpected database healthcheck result: {result}"
                    raise StartupValidationError(msg)
        except SQLAlchemyError as exc:
            msg = f"Database connectivity check failed: {exc}"
            raise StartupValidationError(msg) from exc

    async def dispose(self) -> None:
        """Closes all pooled database connections during graceful shutdown."""
        await self._engine.dispose()
