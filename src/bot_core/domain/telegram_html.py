"""Single source of truth for Telegram HTML tag sets and LLM HTML sanitization.

Responsibility:
    Centralizes Telegram Bot API supported HTML tag constants (shared by the
    composer sanitizer and message splitter) and provides `sanitize_telegram_html`
    to normalize LLM-emitted markup into safe inline Telegram HTML.

Invariants:
    - Zero external or aiogram runtime dependencies (pure stdlib domain module).
    - Every emitted HTML tag is balanced and belongs to `TELEGRAM_INLINE_HTML_TAGS`.
    - Strips accidental Markdown fences, `**bold**` spans, and RAG `[1]` citations.

Dependencies:
    html, html.parser, re, types, typing.

Extension Point:
    Extend `TELEGRAM_SUPPORTED_HTML_TAGS` or `TELEGRAM_INLINE_HTML_TAGS` here
    whenever Telegram Bot API adds new HTML formatting entities.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from types import MappingProxyType
from typing import Final

TELEGRAM_INLINE_HTML_TAGS: Final[frozenset[str]] = frozenset(
    {"b", "i", "u", "s", "code", "tg-spoiler"}
)
TELEGRAM_SUPPORTED_HTML_TAGS: Final[frozenset[str]] = frozenset(
    {
        "b",
        "strong",
        "i",
        "em",
        "u",
        "ins",
        "s",
        "strike",
        "del",
        "code",
        "pre",
        "blockquote",
        "tg-spoiler",
        "a",
    }
)
TELEGRAM_TAG_ALIASES: Final[MappingProxyType[str, str]] = MappingProxyType(
    {"strong": "b", "em": "i", "strike": "s", "del": "s"}
)
TELEGRAM_SELF_CLOSING_BREAKS: Final[frozenset[str]] = frozenset({"br", "hr"})
TELEGRAM_BLOCK_BREAK_TAGS: Final[frozenset[str]] = frozenset({"p", "div"})

_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*```(?:html|markdown|text)?\s*\n?(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_MARKDOWN_BOLD_RE: Final[re.Pattern[str]] = re.compile(r"\*\*(.+?)\*\*")
_RAG_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


class _TelegramHtmlSanitizer(HTMLParser):
    """Strips unsupported HTML tags, converts block breaks to newlines, and balances tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lower = tag.lower()
        normalized = TELEGRAM_TAG_ALIASES.get(lower, lower)
        if normalized in TELEGRAM_SELF_CLOSING_BREAKS:
            self._parts.append("\n")
        elif normalized in TELEGRAM_BLOCK_BREAK_TAGS:
            if self._parts and not self._parts[-1].endswith("\n"):
                self._parts.append("\n")
        elif normalized in TELEGRAM_INLINE_HTML_TAGS:
            self._stack.append(normalized)
            self._parts.append(f"<{normalized}>")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        normalized = TELEGRAM_TAG_ALIASES.get(lower, lower)
        if normalized in TELEGRAM_BLOCK_BREAK_TAGS:
            self._parts.append("\n")
        elif normalized in self._stack:
            while self._stack:
                top = self._stack.pop()
                self._parts.append(f"</{top}>")
                if top == normalized:
                    break

    def handle_data(self, data: str) -> None:
        self._parts.append(html.escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._parts.append(f"&#{name};")

    def finish(self) -> str:
        while self._stack:
            self._parts.append(f"</{self._stack.pop()}>")
        return "".join(self._parts).strip()


def sanitize_telegram_html(raw_text: str) -> str:
    """Normalizes LLM-emitted HTML into clean inline Telegram HTML."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match is not None:
        text = fence_match.group(1)
    text = _MARKDOWN_BOLD_RE.sub(r"<b>\1</b>", text)
    text = _RAG_CITATION_RE.sub("", text)
    parser = _TelegramHtmlSanitizer()
    parser.feed(text)
    parser.close()
    cleaned = parser.finish()
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned
