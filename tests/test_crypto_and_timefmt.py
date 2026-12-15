"""Adversarial tests for FernetVault encryption and UTC-to-user timezone formatting.

Responsibility:
    Verifies:
    1. `FernetVault` roundtrips UTF-8/unicode/empty payloads with non-deterministic IVs.
    2. `FernetVault` rejects tampered ciphertexts and wrong keys with `DecryptionError`.
    3. `FernetVault` fails fast with `StartupValidationError` on malformed keys.
    4. `format_user_dt` converts UTC timestamps accurately across DST boundaries.
    5. `format_user_dt` fails fast on naive datetimes (`ValueError`) and invalid IANA
       timezone names (`ZoneInfoNotFoundError`).

Invariants:
    - Zero external I/O or network dependencies.

Dependencies:
    datetime, zoneinfo, cryptography.fernet, pytest, bot_core.domain.exceptions,
    bot_core.infrastructure.crypto.fernet,
    bot_core.presentation.messaging.timefmt.

Extension Point:
    Add key-rotation tests if MultiFernet support is added later.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfoNotFoundError

import pytest
from cryptography.fernet import Fernet

from bot_core.domain.exceptions import StartupValidationError
from bot_core.infrastructure.crypto.fernet import DecryptionError, FernetVault
from bot_core.presentation.messaging.timefmt import format_user_dt


def test_fernet_vault_roundtrip_and_random_iv() -> None:
    """Encrypts and decrypts arbitrary UTF-8 payloads with fresh IVs per call."""
    key = Fernet.generate_key().decode("ascii")
    vault = FernetVault(key)

    secret = "sk-live-999_\u043f\u0440\u0438\u0432\u0435\u0442_\U0001f512"
    ct1 = vault.encrypt(secret)
    ct2 = vault.encrypt(secret)
    assert ct1 != ct2  # Fernet includes a random 128-bit IV + timestamp
    assert vault.decrypt(ct1) == secret
    assert vault.decrypt(ct2) == secret
    assert vault.decrypt(vault.encrypt("")) == ""


def test_fernet_vault_rejects_tampered_ciphertext_and_wrong_key() -> None:
    """Bit-flipped tokens and mismatched keys raise DecryptionError."""
    vault_a = FernetVault(Fernet.generate_key().decode("ascii"))
    vault_b = FernetVault(Fernet.generate_key().decode("ascii"))

    token = vault_a.encrypt("sensitive-api-key")
    tampered = token[:-4] + (b"AAAA" if not token.endswith(b"AAAA") else b"BBBB")

    with pytest.raises(DecryptionError):
        vault_a.decrypt(tampered)

    with pytest.raises(DecryptionError):
        vault_b.decrypt(token)


def test_fernet_vault_fails_fast_on_invalid_key() -> None:
    """Malformed ENCRYPTION_KEY raises StartupValidationError at bootstrap."""
    with pytest.raises(StartupValidationError):
        FernetVault("not-a-valid-fernet-key")


def test_format_user_dt_handles_dst_and_timezones() -> None:
    """Converts UTC instants accurately for fixed-offset and DST-observing zones."""
    winter_utc = datetime(2026, 1, 15, 18, 30, tzinfo=UTC)
    summer_utc = datetime(2026, 7, 15, 18, 30, tzinfo=UTC)

    assert format_user_dt(winter_utc, user_timezone="Europe/Moscow") == "2026-01-15 21:30"
    assert format_user_dt(winter_utc, user_timezone="America/Los_Angeles") == "2026-01-15 10:30"
    assert format_user_dt(summer_utc, user_timezone="America/Los_Angeles") == "2026-07-15 11:30"


def test_format_user_dt_fails_fast_on_naive_and_invalid_tz() -> None:
    """Rejects naive datetimes (ValueError) and unknown IANA zones (ZoneInfoNotFoundError)."""
    naive_dt = datetime(2026, 6, 1, 12, 0, tzinfo=UTC).replace(tzinfo=None)
    with pytest.raises(ValueError, match="timezone-aware"):
        format_user_dt(naive_dt, user_timezone="UTC")

    aware_dt = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    with pytest.raises(ZoneInfoNotFoundError):
        format_user_dt(aware_dt, user_timezone="Mars/Olympus_Mons")
