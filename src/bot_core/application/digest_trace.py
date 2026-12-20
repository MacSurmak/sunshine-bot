"""Structured admin agent-trace builder and Telegram HTML formatter for cron & test digests.

Responsibility:
    Collects timestamped execution steps and full nickname shortlist batches during
    a single digest generation run (both scheduled broadcasts and admin dry-run tests)
    and renders a concise Telegram HTML debug report with an expandable blockquote
    showing every offered candidate word (`[T]` taste / `[E]` explore).

Invariants:
    - All dynamic text (queries, words, errors, stages) is strictly HTML-escaped.
    - Rendered output is guaranteed to stay within Telegram's 4096-character message limit.
    - Zero module-level mutable state.

Dependencies:
    html, time, collections.abc, dataclasses, typing, bot_core.domain.sunshine,
    bot_core.infrastructure.nicknames.sampler, bot_core.lexicon.schema.

Extension Point:
    Add extra diagnostic sections (e.g. token counts or latency per tool) inside
    `format_admin_trace_html`.
"""

from __future__ import annotations

import html
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final

from bot_core.domain.sunshine import DigestType
from bot_core.infrastructure.nicknames.sampler import SOURCE_TASTE
from bot_core.lexicon.schema import LexiconSchema

type ProgressCallback = Callable[[str], Awaitable[None]]

_MAX_TG_CHARS: Final[int] = 3950
_MAX_TRACE_LINES: Final[int] = 35
_MIN_BLOCKQUOTE_INNER_CHARS: Final[int] = 64
_SLOT_LABEL_MORNING_RU: Final[str] = "Утренний"
_SLOT_LABEL_EVENING_RU: Final[str] = "Вечерний"


@dataclass(frozen=True)
class ShortlistBatchRecord:
    """One batch of candidate words offered to the agent with hidden source tags."""

    batch_index: int
    items: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class TraceSnapshot:
    """Immutable snapshot of a completed digest generation trace for admin reporting."""

    elapsed_sec: int
    steps: tuple[str, ...]
    shortlist_batches: tuple[ShortlistBatchRecord, ...]


class DigestTraceCollector:
    """Accumulates timestamped agent steps and forwards live updates to optional callbacks."""

    def __init__(
        self,
        *,
        l10n: LexiconSchema,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self._l10n = l10n
        self._on_progress = on_progress
        self._started_at = time.monotonic()
        self._steps: list[str] = []
        self._batches: list[ShortlistBatchRecord] = []

    @property
    def elapsed_sec(self) -> int:
        """Returns whole seconds elapsed since the digest run started."""
        return int(time.monotonic() - self._started_at)

    async def emit(self, stage: str) -> None:
        """Records a formatted step line and forwards it to the live progress callback."""
        elapsed = self.elapsed_sec
        line = self._l10n.sunshine.progress_line.format(
            elapsed_sec=elapsed,
            stage=html.escape(stage),
        )
        self._steps.append(line)
        if self._on_progress is not None:
            await self._on_progress(stage)

    def record_shortlist_batch(
        self,
        *,
        batch_index: int,
        words: list[str],
        source_by_word: dict[str, str],
    ) -> None:
        """Stores a full candidate batch with `(word, source)` pairs for admin inspection."""
        items = tuple((word, source_by_word.get(word, "explore")) for word in words)
        self._batches.append(ShortlistBatchRecord(batch_index=batch_index, items=items))

    def snapshot(self) -> TraceSnapshot:
        """Freezes the accumulated trace into an immutable `TraceSnapshot`."""
        return TraceSnapshot(
            elapsed_sec=self.elapsed_sec,
            steps=tuple(self._steps),
            shortlist_batches=tuple(self._batches),
        )


def build_progress_body(
    headline: str,
    progress_lines: list[str] | tuple[str, ...],
    *,
    max_chars: int = _MAX_TG_CHARS,
) -> str:
    """Formats headline plus as many recent progress lines as fit within Telegram's limit."""
    recent = progress_lines[-_MAX_TRACE_LINES:]
    kept: list[str] = []
    used = len(headline)
    for line in reversed(recent):
        extra = (2 if not kept else 1) + len(line)
        if used + extra > max_chars:
            break
        kept.append(line)
        used += extra
    if not kept:
        return headline[:max_chars]
    kept.reverse()
    return f"{headline}\n\n" + "\n".join(kept)


def _format_batch_lines(
    batches: tuple[ShortlistBatchRecord, ...],
    *,
    chosen_base_word: str,
) -> str:
    """Formats all offered candidate words into an expandable Telegram HTML blockquote."""
    if not batches:
        return ""
    blocks: list[str] = []
    for batch in batches:
        taste_n = sum(1 for _, src in batch.items if src == SOURCE_TASTE)
        explore_n = len(batch.items) - taste_n
        formatted_words: list[str] = []
        for word, src in batch.items:
            tag = "T" if src == SOURCE_TASTE else "E"
            escaped = html.escape(word)
            if word == chosen_base_word:
                formatted_words.append(f"<b>{escaped}</b> [{tag}]")
            else:
                formatted_words.append(f"{escaped} [{tag}]")
        blocks.append(
            f"Батч #{batch.batch_index} ({len(batch.items)} слов: {taste_n}T/{explore_n}E): "
            + ", ".join(formatted_words)
        )
    joined = "\n".join(blocks)
    return f"<blockquote expandable>{joined}</blockquote>"


def format_admin_trace_html(
    *,
    l10n: LexiconSchema,
    digest_type: DigestType,
    is_test: bool,
    base_word: str,
    display_word: str,
    word_source: str,
    trace: TraceSnapshot,
    slot_time_label: str,
) -> str:
    """Renders the complete admin debug report (steps + expandable full candidate list)."""
    slot_ru = (
        _SLOT_LABEL_EVENING_RU if digest_type is DigestType.EVENING else _SLOT_LABEL_MORNING_RU
    )
    mode_tag = "ТЕСТ · без записи в БД" if is_test else "ПРОД"
    headline = l10n.sunshine.admin_trace_header.format(
        slot=html.escape(slot_ru),
        mode=html.escape(mode_tag),
        slot_time=html.escape(slot_time_label),
        elapsed_sec=trace.elapsed_sec,
        base_word=html.escape(base_word),
        display_word=html.escape(display_word),
        source=html.escape(word_source),
    )
    words_block = _format_batch_lines(
        trace.shortlist_batches,
        chosen_base_word=base_word,
    )
    reserve_for_words = (len(words_block) + 2) if words_block else 0
    steps_budget = max(800, _MAX_TG_CHARS - reserve_for_words)
    body = build_progress_body(headline, trace.steps, max_chars=steps_budget)
    if not words_block:
        return body
    combined = f"{body}\n\n{words_block}"
    if len(combined) <= _MAX_TG_CHARS:
        return combined
    # Trim expandable word list safely if total exceeds Telegram limit.
    available_inner = _MAX_TG_CHARS - len(body) - len("\n\n<blockquote expandable>…</blockquote>")
    if available_inner <= _MIN_BLOCKQUOTE_INNER_CHARS:
        return body
    inner = words_block.removeprefix("<blockquote expandable>").removesuffix("</blockquote>")
    return f"{body}\n\n<blockquote expandable>{inner[:available_inner]}…</blockquote>"
