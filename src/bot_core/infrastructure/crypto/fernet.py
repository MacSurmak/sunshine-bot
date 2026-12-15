"""Optional Fernet symmetric vault for encrypting sensitive database fields.

Responsibility:
    Provides authenticated encryption (`encrypt`) and decryption (`decrypt`) for
    sensitive strings (such as per-user external API keys or passwords) when
    `ENCRYPTION_KEY` is supplied via `.env`.

Invariants:
    - Validates key format eagerly in `__init__` and fails fast with
      `StartupValidationError` on malformed keys.
    - Never writes keys to disk or `.env` at runtime.

Dependencies:
    cryptography.fernet, bot_core.domain.exceptions.

Extension Point:
    Inject `vault: FernetVault | None` from Dispatcher data when persisting secrets.
"""

from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken

from bot_core.domain.exceptions import BotCoreError, StartupValidationError


class DecryptionError(BotCoreError):
    """Raised when ciphertext fails Fernet authentication or key validation."""


class FernetVault:
    """Authenticated symmetric encryption wrapper around `cryptography.fernet.Fernet`."""

    def __init__(self, key: str) -> None:
        """Validates a URL-safe base64-encoded 32-byte Fernet key."""
        try:
            self._fernet = Fernet(key.encode("utf-8"))
        except (ValueError, TypeError) as exc:
            msg = f"Invalid ENCRYPTION_KEY for FernetVault: {exc}"
            raise StartupValidationError(msg) from exc

    def encrypt(self, plaintext: str) -> bytes:
        """Encrypts UTF-8 plaintext into authenticated Fernet token bytes."""
        return self._fernet.encrypt(plaintext.encode("utf-8"))

    def decrypt(self, ciphertext: bytes) -> str:
        """Decrypts authenticated Fernet token bytes back into UTF-8 plaintext.

        Raises:
            DecryptionError: If the ciphertext was tampered with or encrypted with another key.
        """
        try:
            return self._fernet.decrypt(ciphertext).decode("utf-8")
        except InvalidToken as exc:
            msg = "Failed to decrypt payload: invalid or tampered Fernet token"
            raise DecryptionError(msg) from exc
