"""SQLAlchemy 2.x DeclarativeBase and reusable timestamp mixins.

Responsibility:
    Provides the shared ORM declarative base and naming conventions for deterministic
    Alembic migrations across PostgreSQL and SQLite.

Invariants:
    - Explicit immutable constraint naming convention ensures reproducible Alembic downgrades.

Dependencies:
    datetime, types, typing, sqlalchemy.

Extension Point:
    Inherit all new domain ORM models from `Base` (and optionally `TimestampMixin`).
"""

from __future__ import annotations

from datetime import datetime
from types import MappingProxyType
from typing import Final

from sqlalchemy import DateTime, MetaData, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

_NAMING_CONVENTION: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    }
)


class Base(DeclarativeBase):
    """Root declarative base for all SQLAlchemy ORM models."""

    metadata = MetaData(naming_convention=_NAMING_CONVENTION)


class TimestampMixin:
    """Adds UTC-aware created_at and updated_at columns to ORM models."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
