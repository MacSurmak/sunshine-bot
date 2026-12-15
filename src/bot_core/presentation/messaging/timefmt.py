"""Presentation-layer UTC-to-user-timezone datetime formatter.

Responsibility:
    Converts canonical UTC datetimes (stored in PostgreSQL / used across backend
    services) into a specific user's IANA timezone strictly at render time.

Invariants:
    - Rejects naive datetimes explicitly (`ValueError`) to prevent silent timezone bugs.
    - Fails fast with `ZoneInfoNotFoundError` on invalid IANA timezone identifiers
      (never silently masks corrupted timezone values with UTC).

Dependencies:
    datetime, zoneinfo.

Extension Point:
    Pass `user.timezone` whenever rendering schedules, reminders, or timestamps in UI.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo


def format_user_dt(
    dt_utc: datetime,
    *,
    user_timezone: str,
    fmt: str = "%Y-%m-%d %H:%M",
) -> str:
    """Formats a timezone-aware UTC datetime in `user_timezone`.

    Args:
        dt_utc: Timezone-aware datetime (typically UTC from PostgreSQL).
        user_timezone: Valid IANA timezone name from `User.timezone` (e.g. "Europe/Moscow").
        fmt: strftime format pattern.

    Returns:
        Localized formatted timestamp string.

    Raises:
        ValueError: If `dt_utc` is naive (`tzinfo is None`).
        ZoneInfoNotFoundError: If `user_timezone` is not a valid IANA timezone.
    """
    if dt_utc.tzinfo is None:
        msg = "format_user_dt requires a timezone-aware datetime (got naive datetime)"
        raise ValueError(msg)

    tz = ZoneInfo(user_timezone)
    return dt_utc.astimezone(UTC).astimezone(tz).strftime(fmt)
