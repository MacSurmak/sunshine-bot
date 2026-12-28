"""Database infrastructure exports.

Responsibility:
    Exposes DeclarativeBase, TimestampMixin, and DatabaseManager.

Invariants:
    - All database access is strictly asynchronous via SQLAlchemy 2.x AsyncSession.
    - All database timestamps are stored in UTC (`DateTime(timezone=True)`).

Dependencies:
    sqlalchemy, bot_core.infrastructure.db.*, bot_core.domain.base.

Extension Point:
    Export new repository classes here as domain tables grow.
"""

from typing import Final

from bot_core.domain.base import Base, TimestampMixin
from bot_core.infrastructure.db.engine import DatabaseManager

__all__: Final[tuple[str, ...]] = ("Base", "DatabaseManager", "TimestampMixin")
