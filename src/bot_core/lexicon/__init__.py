"""Strongly typed localization package (YAML SSOT + startup parity validation).

Responsibility:
    Exposes LexiconRegistry, LexiconSchema, load_lexicon, and Russian pluralization.

Invariants:
    - Zero UI strings may be hardcoded outside `locales/{lang}/*.yaml`.

Dependencies:
    bot_core.lexicon.loader, bot_core.lexicon.plural, bot_core.lexicon.schema.

Extension Point:
    Extend section models in `schema.py` when adding new feature locale files.
"""

from typing import Final

from bot_core.lexicon.loader import LexiconRegistry, load_lexicon
from bot_core.lexicon.plural import plural_ru
from bot_core.lexicon.schema import AdminLexicon, CommonLexicon, ErrorsLexicon, LexiconSchema

__all__: Final[tuple[str, ...]] = (
    "AdminLexicon",
    "CommonLexicon",
    "ErrorsLexicon",
    "LexiconRegistry",
    "LexiconSchema",
    "load_lexicon",
    "plural_ru",
)
