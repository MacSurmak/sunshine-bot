"""Canonical formatting, Russian calendar, geo-distance, and JSON typing helpers.

Responsibility:
    Provides single-source-of-truth stateless domain utilities reused across
    application and infrastructure layers:
    - Signed integer/float and Celsius formatting without `+0°C`/`-0°C` artifacts.
    - Russian weekday/month names and human-readable date formatting.
    - WGS84 great-circle distance (`haversine_meters`).
    - Recursive JSON value type aliases (`JsonPrimitive`, `JsonValue`).

Invariants:
    - Pure stateless functions and immutable constants with zero side effects.
    - Exact zero (or values rounding to zero at the requested precision) is always
      formatted without a leading `+` or `-` sign.

Dependencies:
    datetime, math, typing (Python standard library only).

Extension Point:
    Add future shared numeric, date, or coordinate helpers here rather than
    duplicating them across application or client modules.
"""

from __future__ import annotations

import html
import math
import re
from datetime import date
from typing import Final

type JsonPrimitive = str | int | float | bool | None
type JsonValue = JsonPrimitive | list[JsonValue] | dict[str, JsonValue]

_ZERO_EPSILON: Final[float] = 1e-9
_CLIMATE_ZERO_DELTA_C: Final[float] = 0.05
_EARTH_RADIUS_M: Final[float] = 6_371_000.0

WEEKDAYS_RU: Final[tuple[str, ...]] = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)
MONTHS_GENITIVE_RU: Final[tuple[str, ...]] = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)


def format_signed_int(value: int) -> str:
    """Formats an integer with a leading `+` only when strictly positive (`0` has no sign)."""
    if value == 0:
        return "0"
    return f"{value:+d}"


def format_signed_float(value: float, *, decimals: int = 1) -> str:
    """Formats a float with a leading `+` only when strictly positive after rounding."""
    rounded = round(value, decimals)
    if abs(rounded) < _ZERO_EPSILON:
        if decimals <= 0:
            return "0"
        return f"{0.0:.{decimals}f}"
    if decimals <= 0:
        return format_signed_int(round(rounded))
    return f"{rounded:+.{decimals}f}"


def format_temp_c(value: int | float, *, decimals: int = 0) -> str:
    """Formats a Celsius temperature without `+0°C` or `-0°C` artifacts."""
    if isinstance(value, int) and decimals <= 0:
        return f"{format_signed_int(value)}°C"
    return f"{format_signed_float(float(value), decimals=decimals)}°C"


def format_climate_comparison(delta_c: float) -> str:
    """Formats a Russian comparison phrase for temperature delta against the 30-year normal."""
    if abs(delta_c) < _CLIMATE_ZERO_DELTA_C:
        return "ровно на уровне 30-летней нормы"
    delta_str = format_signed_float(delta_c, decimals=1)
    direction = "теплее" if delta_c > 0 else "холоднее"
    return f"{delta_str}°C, {direction} 30-летней нормы"


def format_russian_date(value: date) -> str:
    """Formats a calendar date as `14 июля 2024 (воскресенье)`."""
    weekday = WEEKDAYS_RU[value.weekday()]
    month_name = MONTHS_GENITIVE_RU[value.month - 1]
    return f"{value.day} {month_name} {value.year} ({weekday})"


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in meters between two WGS84 points."""
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    sin_lat = math.sin(d_lat / 2.0)
    sin_lon = math.sin(d_lon / 2.0)
    a = (
        sin_lat * sin_lat
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * sin_lon * sin_lon
    )
    return 2.0 * _EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


_FENCED_CODE_RE: Final[re.Pattern[str]] = re.compile(
    r"```(?:[A-Za-z0-9_+-]+)?\n(.*?)```",
    re.DOTALL,
)
_INLINE_CODE_RE: Final[re.Pattern[str]] = re.compile(r"`([^`\n]+)`")
_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"(?m)^#{1,6}\s+(.+)$")
_BULLET_RE: Final[re.Pattern[str]] = re.compile(r"(?m)^([ \t]*)[*-]\s+")
_BOLD_AST_RE: Final[re.Pattern[str]] = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_BOLD_UND_RE: Final[re.Pattern[str]] = re.compile(r"__(?=\S)(.+?)(?<=\S)__")
_ITALIC_AST_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)\*(?=\S)([^\*\n]+?)(?<=\S)\*(?!\w)"
)


def markdown_to_telegram_html(text: str) -> str:
    """Converts safe subset of Markdown to Telegram-valid HTML without raw tag injection."""
    escaped = html.escape(text, quote=False)
    placeholders: list[str] = []

    def _stash_fenced(match: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(f"<pre>{match.group(1).strip()}</pre>")
        return f"\x00CODE{idx}\x00"

    def _stash_inline(match: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(f"<code>{match.group(1)}</code>")
        return f"\x00CODE{idx}\x00"

    rendered = _FENCED_CODE_RE.sub(_stash_fenced, escaped)
    rendered = _INLINE_CODE_RE.sub(_stash_inline, rendered)
    rendered = _HEADING_RE.sub(r"<b>\1</b>", rendered)
    rendered = _BULLET_RE.sub(r"\1• ", rendered)
    rendered = _BOLD_AST_RE.sub(r"<b>\1</b>", rendered)
    rendered = _BOLD_UND_RE.sub(r"<b>\1</b>", rendered)
    rendered = _ITALIC_AST_RE.sub(r"<i>\1</i>", rendered)

    for idx, snippet in enumerate(placeholders):
        rendered = rendered.replace(f"\x00CODE{idx}\x00", snippet)
    return rendered
