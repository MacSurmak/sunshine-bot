"""Core package for the strictly typed aiogram 3.x Telegram bot template.

Responsibility:
    Exposes the package version constant used in startup logs and health endpoints.

Invariants:
    - Version string follows Semantic Versioning (`MAJOR.MINOR.PATCH`).

Dependencies:
    typing.

Extension Point:
    Bump `__version__` alongside `pyproject.toml` on each template release.
"""

from __future__ import annotations

from typing import Final

__version__: Final[str] = "1.4.0"
