"""Repository package exports for core relational entities.

Responsibility:
    Exposes UserRepository and InviteRepository encapsulating all SQL queries.

Invariants:
    - Presentation handlers must NEVER write raw SQLAlchemy queries directly;
      all persistence passes through repository methods.

Dependencies:
    bot_core.infrastructure.db.repos.user_repo, invite_repo.

Extension Point:
    Add feature-specific repositories here (e.g. `NicknameRepository`).
"""

from typing import Final

from bot_core.infrastructure.db.repos.invite_repo import InviteRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository, UserStats

__all__: Final[tuple[str, ...]] = ("InviteRepository", "UserRepository", "UserStats")
