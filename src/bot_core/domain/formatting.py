"""Canonical numeric and temperature formatting helpers without signed-zero artifacts.

Responsibility:
    Provides single-source-of-truth formatting functions for signed integers,
    signed floats, and Celsius temperatures so `+0°C` / `-0°C` / `+0.0°C` never
    appear in weather cards, prompt telemetry, or climate anomaly summaries.

Invariants:
    - Pure stateless functions with zero side effects.
    - Exact zero (or values rounding to zero at the requested precision) is always
      formatted without a leading `+` or `-` sign.

Dependencies:
    None (Python standard library only).

Extension Point:
    Add future shared numeric formatting helpers (e.g. pressure, precipitation)
    here rather than duplicating format strings across modules.
"""

from __future__ import annotations

from typing import Final

_ZERO_EPSILON: Final[float] = 1e-9
_CLIMATE_ZERO_DELTA_C: Final[float] = 0.05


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
