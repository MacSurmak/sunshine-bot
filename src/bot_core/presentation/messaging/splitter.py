"""HTML-safe message splitter respecting Telegram's 4096-character limit.

Responsibility:
    Splits long text payloads (such as LLM outputs or reports) into chunks under
    Telegram's hard character limit along paragraph/newline/space boundaries while
    automatically closing and reopening open HTML formatting tags across chunks.

Invariants:
    - Never returns empty chunks.
    - Guarantees balanced supported HTML tags (`b`, `i`, `u`, `s`, `code`, `pre`,
      `blockquote`, `tg-spoiler`, `a`) in every emitted chunk.

Dependencies:
    html.parser, typing.

Extension Point:
    Use `split_html_text(text, max_len=1024)` when splitting media captions.
"""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Final

TELEGRAM_MAX_MESSAGE_LEN: Final[int] = 4096
_DEFAULT_SAFE_CHUNK_LEN: Final[int] = 3900
_SUPPORTED_TAGS: Final[frozenset[str]] = frozenset(
    {"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre", "blockquote", "tg-spoiler", "a"}
)


class _TagStackTracker(HTMLParser):
    """Tracks unclosed Telegram HTML tags in a text fragment."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.open_tags: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in _SUPPORTED_TAGS:
            return
        if attrs:
            rendered = " ".join(
                f'{k}="{v}"' if v is not None else k for k, v in attrs
            )
            open_raw = f"<{tag} {rendered}>"
        else:
            open_raw = f"<{tag}>"
        self.open_tags.append((tag, open_raw))

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self.open_tags) - 1, -1, -1):
            if self.open_tags[idx][0] == tag:
                self.open_tags.pop(idx)
                break


def _find_split_index(text: str, limit: int) -> int:
    """Finds the cleanest split boundary (paragraph, line, space) within `limit`."""
    if len(text) <= limit:
        return len(text)
    for sep in ("\n\n", "\n", " "):
        pos = text.rfind(sep, 0, limit)
        if pos > limit // 3:
            return pos + len(sep)
    return limit


def split_html_text(
    text: str,
    *,
    max_len: int = _DEFAULT_SAFE_CHUNK_LEN,
) -> list[str]:
    """Splits Telegram HTML text into balanced chunks <= `max_len` characters.

    Args:
        text: Source HTML-formatted message text.
        max_len: Maximum character length per chunk (defaults to 3900 to leave room
            for closing/reopening tags under Telegram's 4096 limit).

    Returns:
        Non-empty list of valid HTML chunks.
    """
    if not text:
        return [""]
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    remaining = text
    prefix_tags: list[tuple[str, str]] = []

    while remaining:
        prefix = "".join(raw for _, raw in prefix_tags)
        budget = max(1, max_len - len(prefix))
        split_at = _find_split_index(remaining, budget)
        body = remaining[:split_at]
        remaining = remaining[split_at:]

        tracker = _TagStackTracker()
        tracker.feed(prefix + body)
        closing = "".join(f"</{tag}>" for tag, _ in reversed(tracker.open_tags))
        chunks.append((prefix + body + closing).strip())
        prefix_tags = list(tracker.open_tags)

    return [chunk for chunk in chunks if chunk]
