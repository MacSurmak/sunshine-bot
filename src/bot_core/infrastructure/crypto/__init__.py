"""Optional symmetric encryption helpers (Fernet).

Responsibility:
    Exposes `FernetVault` for encrypting sensitive user credentials or API tokens
    stored in PostgreSQL when `ENCRYPTION_KEY` is configured in `.env`.

Invariants:
    - Never auto-generates or writes keys to `.env` at runtime.

Dependencies:
    bot_core.infrastructure.crypto.fernet.

Extension Point:
    Inject `vault: FernetVault | None` into handlers/services that store secrets.
"""

from typing import Final

from bot_core.infrastructure.crypto.fernet import FernetVault

__all__: Final[tuple[str, ...]] = ("FernetVault",)
