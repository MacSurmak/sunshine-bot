"""Russian pluralization helper for numeric UI templates.

Responsibility:
    Selects the grammatically correct Slavic plural form (1, 2-4, 5+) for integer
    counts without pulling in heavy external i18n DSL compilers.

Invariants:
    - Pure deterministic function with zero side effects.

Dependencies:
    Standard library only.

Extension Point:
    Add locale-specific plural helpers alongside `plural_ru` if additional languages
    require non-trivial plural rules.
"""

from __future__ import annotations

from typing import Final

_ELEVEN: Final[int] = 11
_FOURTEEN: Final[int] = 14
_TWO: Final[int] = 2
_FOUR: Final[int] = 4


def plural_ru(count: int, forms: tuple[str, str, str]) -> str:
    """Returns the Russian plural form matching `count`.

    Args:
        count: Non-negative or negative integer count.
        forms: Tuple of `(one, few, many)`, e.g. `("день", "дня", "дней")`.

    Returns:
        Selected noun form string.
    """
    n = abs(count) % 100
    if _ELEVEN <= n <= _FOURTEEN:
        return forms[2]
    last_digit = n % 10
    if last_digit == 1:
        return forms[0]
    if _TWO <= last_digit <= _FOUR:
        return forms[1]
    return forms[2]
