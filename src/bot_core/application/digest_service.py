"""Unified v3.0 DAG digest orchestration, final LLM composer, and Rich Message delivery.

Responsibility:
    Orchestrates the complete digest lifecycle cleanly on top of the generic
    `ArtifactBus` and `ModifierRegistry`:
    1. Resolves active modifier IDs (either from declarative `DigestSlotSettings`
       with anti-repeat cooldown & same-day slot exclusions, or from explicit
       admin test checklist selections).
    2. Runs the topological modifier DAG (`run_modifier_dag`), collecting
       `COMPOSER_BRIEFS`, `RICH_SECTIONS`, `MEDIA_ASSETS`, and `HISTORY_TAGS`
       without any modifier-specific branches in this service.
    3. Executes the final `DigestComposer` LLM loop with a 100% static system
       prompt (`prompts/composer.md`), zero verbatim past digest texts, blind
       nickname sampling (`get_nickname_candidates`) and
       `submit_digest`.
    4. Assembles a native Telegram Bot API 10+ `InputRichMessage` via
       `build_rich_digest` and delivers it strictly via `send_rich_notice`
       (zero legacy `sendMessage`/`sendPhoto` fallback).

Invariants:
    - Test runs (`generate_test_digest`) NEVER write to `daily_digests`,
      `digest_deliveries`, or `shortlist_logs`.
    - Production runs (`run_scheduled_digest`) generate ONE shared digest per
      slot and deliver it to every recipient, recording `DigestDelivery` rows
      and structured anti-repeat metadata (`serialize_run_metadata`).
    - Zero verbatim past digest texts are ever injected into the LLM prompt.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    collections.abc, dataclasses, datetime, html.parser, json, secrets, time,
    typing, aiogram.types, loguru, sqlalchemy.ext.asyncio,
    bot_core.application.digest_trace, bot_core.application.pipeline.*,
    bot_core.config.settings, bot_core.domain.*, bot_core.infrastructure.*,
    bot_core.presentation.*.

Extension Point:
    Register new `ModifierAdapter` plugins in `ModifierRegistry` and reference
    them in `config.yaml` `digest.slots` without changing `DigestService`.
"""

from __future__ import annotations

import html
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from types import MappingProxyType
from typing import Final

from aiogram.types import InputRichMessage
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.application.digest_trace import (
    DigestTraceRecorder,
    TraceSnapshot,
    format_admin_trace_html,
)
from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    HISTORY_TAGS,
    RICH_SECTIONS,
    ComposerBrief,
    RichSection,
    parse_digest_history,
    serialize_run_metadata,
)
from bot_core.application.pipeline.bus import ArtifactBus, run_modifier_dag
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.registry import ModifierDescriptor, ModifierRegistry
from bot_core.application.pipeline.rich_builder import build_rich_digest, strip_section_markers
from bot_core.application.pipeline.subagent import SubagentRunner
from bot_core.config.settings import DigestSlotSettings, Settings
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import WEEKDAYS_RU, JsonValue, format_russian_date
from bot_core.domain.sunshine import DailyDigest, DigestReaction
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    LlmResponse,
    OpenWebUiClient,
    ToolSchema,
    make_tool_result_message,
    make_user_message,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    RATING_WEIGHTS,
    NicknameSpace,
    ReactionRecord,
    SamplerError,
    SamplerState,
    make_sampler_config,
    sample_blind_shortlist,
)
from bot_core.infrastructure.prompts.loader import PromptLoader, PromptLoadError
from bot_core.presentation.keyboards.sunshine_kb import (
    digest_reaction_kb,
    plain_digest_kb,
    test_digest_result_kb,
)
from bot_core.presentation.messaging.screen_manager import ScreenManager

_COMPOSER_PROMPT_NAME: Final[str] = "composer"
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_MAX_SHORTLIST_CALLS: Final[int] = 4
_TRANSIENT_LLM_RETRIES: Final[int] = 1
_MIN_DIGEST_TEXT_CHARS: Final[int] = 60

_ALLOWED_HTML_TAGS: Final[frozenset[str]] = frozenset({"b", "i", "u", "s", "code", "tg-spoiler"})
_TAG_ALIASES: Final[MappingProxyType[str, str]] = MappingProxyType(
    {"strong": "b", "em": "i", "strike": "s", "del": "s"}
)
_SELF_CLOSING_BREAKS: Final[frozenset[str]] = frozenset({"br", "hr"})
_BLOCK_BREAK_TAGS: Final[frozenset[str]] = frozenset({"p", "div"})

_GET_NICKNAME_TOOL_NAME: Final[str] = "get_nickname_candidates"
_SUBMIT_DIGEST_TOOL_NAME: Final[str] = "submit_digest"

def _build_composer_tools(*, include_nickname: bool) -> tuple[ToolSchema, ...]:
    """Builds the OpenAI function-calling tool schemas for the composer LLM loop."""
    html_prop: dict[str, JsonValue] = {
        "type": "string",
        "description": (
            "Final Russian Telegram digest text with basic inline HTML "
            "(<b>, <i>, <u>, <s>, <code>) and standalone [[section:<id>]] "
            "markers placed after corresponding paragraphs."
        ),
    }
    if not include_nickname:
        submit_plain: ToolSchema = {
            "type": "function",
            "function": {
                "name": _SUBMIT_DIGEST_TOOL_NAME,
                "description": "Submit the final composed Russian digest.",
                "parameters": {
                    "type": "object",
                    "properties": {"html_text": html_prop},
                    "required": ["html_text"],
                },
            },
        }
        return (submit_plain,)

    nickname_schema: ToolSchema = {
        "type": "function",
        "function": {
            "name": _GET_NICKNAME_TOOL_NAME,
            "description": (
                "Return a fresh blind shuffled batch of candidate Russian nouns for the "
                "digest nickname. Call this first; call again only if no candidate fits."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    submit_with_nickname: ToolSchema = {
        "type": "function",
        "function": {
            "name": _SUBMIT_DIGEST_TOOL_NAME,
            "description": (
                "Submit the final composed Russian digest once nickname selection is complete."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_word": {
                        "type": "string",
                        "description": "Exact unmodified dictionary word from get_nickname_candidates.",
                    },
                    "display_word": {
                        "type": "string",
                        "description": "Noun-only vocative form of base_word.",
                    },
                    "html_text": html_prop,
                },
                "required": ["base_word", "display_word", "html_text"],
            },
        },
    }
    return (nickname_schema, submit_with_nickname)


class DigestGenerationError(BotCoreError):
    """Raised when the digest pipeline or composer cannot produce a valid digest."""


@dataclass(frozen=True)
class DigestDeliveryResult:
    """Outcome summary returned to admin commands and scheduler logs."""

    digest_id: int | None
    slot_id: str
    slot_label: str
    base_word: str
    display_word: str
    word_source: str
    elapsed_sec: float
    trace: TraceSnapshot
    slot_time_label: str
    modifier_ids: tuple[str, ...]


@dataclass(frozen=True)
class _SubmittedDigest:
    base_word: str
    display_word: str
    word_source: str
    html_text: str


@dataclass(frozen=True)
class _DigestRecipient:
    user_id: int
    telegram_id: int
    lang: str
    is_admin: bool


@dataclass(frozen=True)
class _GeneratedDigest:
    slot_id: str
    slot_label: str
    base_word: str
    display_word: str
    word_source: str
    preview_html: str
    rich_message: InputRichMessage
    weather_json: str
    offered_words: tuple[str, ...]
    modifier_ids: tuple[str, ...]
    trace: TraceSnapshot
    slot_time_label: str


_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*```(?:html|markdown|text)?\s*\n?(.*?)\n?```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_MARKDOWN_BOLD_RE: Final[re.Pattern[str]] = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_RAG_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\[)\s*\[\d+(?:\s*,\s*\d+)*\](?!\])")
_FIRST_PERSON_FEMININE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\bя\s+(?:тут\s+|сегодня\s+|вчера\s+|уже\s+|ещё\s+|еще\s+|тоже\s+|сама\s+|просто\s+|недавно\s+|только\s+что\s+)?"
    r"(?:нашла|вспомнила|подумала|решила|увидела|заметила|посмотрела|наткнулась|хотела|листала|прочитала|почитала|выбрала|собрала|рада)\b"
    r"|(?:^|[.!?\n]\s*)(?:кстати,\s*|а\s+ещё\s+|а\s+еще\s+|сегодня\s+|просто\s+)?"
    r"(?:нашла|вспомнила|подумала|решила|увидела|заметила|посмотрела|наткнулась|хотела|листала|прочитала|почитала)\b"
    r")",
    re.IGNORECASE,
)


class _TelegramHtmlSanitizer(HTMLParser):
    """Strips unsupported HTML tags while preserving safe inline Telegram formatting."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = _TAG_ALIASES.get(tag.lower(), tag.lower())
        if normalized in _SELF_CLOSING_BREAKS:
            self._parts.append("\n")
        elif normalized == "a":
            href = ""
            for key, val in attrs:
                if key.lower() == "href" and val is not None:
                    href = val.strip()
                    break
            if href.startswith(("http://", "https://")):
                self._stack.append("a")
                self._parts.append(f'<a href="{html.escape(href, quote=True)}">')
        elif normalized in _ALLOWED_HTML_TAGS:
            self._stack.append(normalized)
            self._parts.append(f"<{normalized}>")

    def handle_endtag(self, tag: str) -> None:
        normalized = _TAG_ALIASES.get(tag.lower(), tag.lower())
        if normalized in _BLOCK_BREAK_TAGS:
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


def _ensure_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def build_sampler_state(
    *,
    digests: Sequence[DailyDigest],
    cooldown_words: set[str],
    space: NicknameSpace,
    now_utc: datetime,
) -> SamplerState:
    """Builds `SamplerState` from recent DB digests and shortlist cooldown words."""
    shown_indices: list[int] = []
    shown_ages: list[float] = []
    likes: list[ReactionRecord] = []
    dislikes: list[ReactionRecord] = []

    for digest in digests:
        idx = space.word_to_index.get(digest.base_word)
        if idx is None:
            continue
        created = digest.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        age_days = max(0.0, (now_utc - created).total_seconds() / 86400.0)
        shown_indices.append(idx)
        shown_ages.append(age_days)
        if digest.reaction in (DigestReaction.RATE_5.value, DigestReaction.RATE_4.value):
            weight = (
                digest.reaction_weight
                if digest.reaction_weight > 0.0
                else RATING_WEIGHTS[digest.reaction]
            )
            likes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))
        elif digest.reaction in (DigestReaction.RATE_1.value, DigestReaction.RATE_2.value):
            weight = (
                digest.reaction_weight
                if digest.reaction_weight > 0.0
                else RATING_WEIGHTS[digest.reaction]
            )
            dislikes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))

    excluded = frozenset(
        space.word_to_index[word] for word in cooldown_words if word in space.word_to_index
    )
    return SamplerState(
        shown_indices=tuple(shown_indices),
        shown_age_days=tuple(shown_ages),
        likes=tuple(likes),
        dislikes=tuple(dislikes),
        session_excluded=excluded,
    )


def _collect_same_day_excluded_modifiers(
    digests: Sequence[DailyDigest],
    *,
    excluded_slots: frozenset[str],
    local_today: date,
    settings: Settings,
) -> frozenset[str]:
    """Extracts modifier IDs already used today in slots listed in `exclude_same_day_from`."""
    if not excluded_slots:
        return frozenset()
    blobs: list[str] = []
    for item in digests:
        if item.digest_type not in excluded_slots:
            continue
        created_local = _ensure_utc(item.created_at).astimezone(settings.tz)
        if created_local.date() == local_today:
            blobs.append(item.weather_json)
    if not blobs:
        return frozenset()
    parsed = parse_digest_history(blobs)
    combined: set[str] = set()
    for mod_set in parsed.recent_modifier_sets:
        combined.update(mod_set)
    return frozenset(combined)




def _format_composer_user_prompt(
    *,
    slot_label: str,
    reference_local_dt: datetime,
    briefs: Sequence[ComposerBrief],
    sections: Sequence[RichSection],
    include_nickname: bool,
) -> str:
    """Assembles the clean, past-text-free factual user prompt for `DigestComposer`."""
    date_ru = f"{format_russian_date(reference_local_dt.date())} ({WEEKDAYS_RU[reference_local_dt.weekday()]})"
    time_str = reference_local_dt.strftime("%H:%M")
    lines: list[str] = [
        f"Выпуск: {slot_label}",
        f"Дата и время выпуска: {date_ru}, {time_str}",
        "",
    ]
    ordered_briefs = sorted(briefs, key=lambda item: item.priority)
    for brief in ordered_briefs:
        lines.append(f"## {brief.heading}")
        lines.append(brief.body)
        lines.append("")

    if sections:
        lines.append("## Готовые визуальные секции (вставь каждый маркер отдельной строкой ПОСЛЕ соответствующего абзаца)")
        for sec in sections:
            lines.append(f"- [[section:{sec.section_id}]] — {sec.title}")
        lines.append("")

    if include_nickname:
        lines.append(
            "Сначала запроси `get_nickname_candidates`, затем сплети все факты в цельное живое письмо "
            "без упоминания служебных названий рубрик и отправь его через `submit_digest`."
        )
    else:
        lines.append(
            "Сплети все факты в цельное живое письмо "
            "без упоминания служебных названий рубрик и отправь его через `submit_digest`."
        )
    return "\n".join(lines)


def _check_digest_body(sanitized: str) -> str | None:
    """Validates minimum length and masculine first-person consistency of sanitized digest HTML."""
    plain = strip_section_markers(sanitized)
    if len(plain) < _MIN_DIGEST_TEXT_CHARS:
        return "html_text is too short; write a complete warm digest covering all active blocks."
    plain_no_tags = re.sub(r"<[^>]+>", "", plain)
    gender_match = _FIRST_PERSON_FEMININE_RE.search(plain_no_tags)
    if gender_match is not None:
        slip = gender_match.group(0).strip()
        return (
            f"First-person feminine gender slip detected ('{slip}'). "
            "Author is strictly masculine first-person; rewrite the verb in masculine form and resubmit."
        )
    return None


def _validate_nickname_fields(
    arguments: dict[str, JsonValue],
    offered_sources: dict[str, str],
) -> tuple[tuple[str, str, str] | None, str]:
    base_raw = arguments.get("base_word")
    display_raw = arguments.get("display_word")
    if not isinstance(base_raw, str) or not isinstance(display_raw, str):
        return None, "base_word, display_word, and html_text must all be non-empty strings."
    base_word = base_raw.strip()
    display_word = display_raw.strip()
    if not base_word or not display_word:
        return None, "base_word and display_word must not be empty."
    if not offered_sources:
        return None, "Call get_nickname_candidates before calling submit_digest."
    if base_word not in offered_sources:
        return (
            None,
            f"base_word '{base_word}' was not in any offered batch. Pick an exact word from get_nickname_candidates.",
        )
    return (base_word, display_word, offered_sources[base_word]), ""


def _validate_submitted_digest(
    *,
    arguments: dict[str, JsonValue],
    offered_sources: dict[str, str],
    include_nickname: bool,
) -> tuple[_SubmittedDigest | None, str]:
    html_raw = arguments.get("html_text")
    if not isinstance(html_raw, str):
        return None, "html_text must be a non-empty string."

    sanitized = sanitize_telegram_html(html_raw)
    body_err = _check_digest_body(sanitized)
    if body_err is not None:
        return None, body_err

    if not include_nickname:
        return (
            _SubmittedDigest(
                base_word="",
                display_word="",
                word_source="none",
                html_text=sanitized,
            ),
            "",
        )

    nick_tuple, nick_err = _validate_nickname_fields(arguments, offered_sources)
    if nick_tuple is None:
        return None, nick_err
    base_word, display_word, word_source = nick_tuple
    return (
        _SubmittedDigest(
            base_word=base_word,
            display_word=display_word,
            word_source=word_source,
            html_text=sanitized,
        ),
        "",
    )


class DigestService:
    """Unified v3.0 DAG digest pipeline service with pure Telegram Rich Message delivery."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        llm_client: OpenWebUiClient,
        prompt_loader: PromptLoader,
        screen_manager: ScreenManager,
        settings: Settings,
        registry: ModifierRegistry,
        subagent_runner: SubagentRunner,
        nickname_space: NicknameSpace | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._llm = llm_client
        self._prompts = prompt_loader
        self._screen_manager = screen_manager
        self._settings = settings
        self._registry = registry
        self._subagent = subagent_runner
        self._space = nickname_space

    def registered_modifiers(self) -> tuple[ModifierDescriptor, ...]:
        """Returns UI metadata for all registered DAG modifiers."""
        return self._registry.descriptors()

    def default_test_modifier_ids(self) -> tuple[str, ...]:
        """Returns default checked modifiers for the admin test checklist UI."""
        first_slot = self._settings.digest.slots[0]
        available = set(self._registry.all_ids())
        defaults = [mod_id for mod_id in first_slot.required if mod_id in available]
        for mod_id in first_slot.random_pool[:2]:
            if mod_id in available and mod_id not in defaults:
                defaults.append(mod_id)
        return tuple(defaults)

    def pick_random_test_modifier_ids(self) -> tuple[str, ...]:
        """Picks a fresh random valid modifier set for the test checklist quick-random action."""
        slots = self._settings.digest.slots
        chosen_slot = slots[secrets.randbelow(len(slots))]
        return self._registry.select_for_slot(
            required=chosen_slot.required,
            random_pool=chosen_slot.random_pool,
            random_min=chosen_slot.random_min,
            random_max=chosen_slot.random_max,
            recent_sets=(),
        )

    def resolve_reference_time(self, slot: DigestSlotSettings | None) -> datetime:
        """Returns today's local date stamped with the slot's configured HH:MM (or current time)."""
        now_local = datetime.now(self._settings.tz)
        if slot is None:
            return now_local
        return now_local.replace(hour=slot.hour, minute=slot.minute, second=0, microsecond=0)

    async def _complete_with_retry(
        self,
        messages: list[ChatMessage],
        *,
        tools: Sequence[ToolSchema],
        on_llm_call: Callable[[], None] | None = None,
    ) -> LlmResponse:
        last_error: LlmClientError | None = None
        for attempt in range(_TRANSIENT_LLM_RETRIES + 1):
            try:
                if on_llm_call is not None:
                    on_llm_call()
                return await self._llm.complete(
                    messages,
                    tools=tools,
                )
            except LlmClientError as exc:
                last_error = exc
                logger.warning("Composer LLM attempt {} failed: {}", attempt + 1, exc)
        msg = f"Composer LLM failed after retries: {last_error}"
        raise DigestGenerationError(msg) from last_error

    async def _load_composer_prompt(self) -> str:
        try:
            return await self._prompts.read(_COMPOSER_PROMPT_NAME)
        except PromptLoadError as exc:
            msg = f"Failed to load composer prompt '{_COMPOSER_PROMPT_NAME}': {exc}"
            raise DigestGenerationError(msg) from exc

    def _execute_nickname_candidates(
        self,
        *,
        state: SamplerState,
        already_offered: set[str],
        offered_sources: dict[str, str],
        shortlist_calls: int,
        trace: DigestTraceRecorder,
    ) -> tuple[dict[str, JsonValue], int]:
        if shortlist_calls >= _MAX_SHORTLIST_CALLS:
            return (
                {
                    "error": (
                        f"Batch limit ({_MAX_SHORTLIST_CALLS}) reached. "
                        "Choose the best word from previously offered batches."
                    )
                },
                shortlist_calls,
            )
        if self._space is None:
            msg = "NicknameSpace is not loaded; cannot sample nickname candidates"
            raise DigestGenerationError(msg)

        extra_excluded = frozenset(
            self._space.word_to_index[w]
            for w in already_offered
            if w in self._space.word_to_index
        )
        effective_state = SamplerState(
            shown_indices=state.shown_indices,
            shown_age_days=state.shown_age_days,
            likes=state.likes,
            dislikes=state.dislikes,
            session_excluded=state.session_excluded | extra_excluded,
        )
        sampler_cfg = make_sampler_config(
            taste_count=self._settings.digest.taste_count,
            explore_count=self._settings.digest.explore_count,
        )
        try:
            shortlist = sample_blind_shortlist(
                self._space,
                effective_state,
                sampler_cfg,
                seed=secrets.randbits(63),
            )
        except SamplerError as exc:
            msg = f"Nickname sampler failed: {exc}"
            raise DigestGenerationError(msg) from exc

        new_calls = shortlist_calls + 1
        words: list[JsonValue] = list(shortlist.blind_words)
        batch_pairs: list[tuple[str, str]] = []
        for word in shortlist.blind_words:
            source = shortlist.source_by_word.get(word, "explore")
            already_offered.add(word)
            offered_sources[word] = source
            batch_pairs.append((word, source))

        trace.record_shortlist_batch(batch_index=new_calls, items=tuple(batch_pairs))
        return (
            {
                "candidates": words,
                "remaining_batches": _MAX_SHORTLIST_CALLS - new_calls,
            },
            new_calls,
        )

    async def _run_composer_loop(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        sampler_state: SamplerState,
        include_nickname: bool,
        trace: DigestTraceRecorder,
        on_progress: Callable[[str], Awaitable[None]] | None,
    ) -> tuple[_SubmittedDigest, tuple[str, ...]]:
        tools = _build_composer_tools(include_nickname=include_nickname)
        messages: list[ChatMessage] = [
            {"role": "system", "content": system_prompt},
            make_user_message(user_prompt),
        ]
        already_offered: set[str] = set()
        offered_sources: dict[str, str] = {}
        shortlist_calls = 0
        max_steps = self._settings.llm.max_tool_steps

        async def _notify(text: str) -> None:
            trace.record_step(text)
            if on_progress is not None:
                await on_progress(text)

        for step in range(1, max_steps + 1):
            await _notify(f"Композитор (шаг {step}): запрос к LLM…")
            response = await self._complete_with_retry(
                messages,
                tools=tools,
                on_llm_call=trace.record_llm_call,
            )
            messages.append(response.to_assistant_message())

            if not response.tool_calls:
                nudge = (
                    "Используй инструменты: сначала `get_nickname_candidates`, затем `submit_digest`."
                    if include_nickname
                    else "Отправь готовый текст через инструмент `submit_digest`."
                )
                messages.append(make_user_message(nudge))
                continue

            for tool_call in response.tool_calls:
                if tool_call.name == _GET_NICKNAME_TOOL_NAME and include_nickname:
                    payload, shortlist_calls = self._execute_nickname_candidates(
                        state=sampler_state,
                        already_offered=already_offered,
                        offered_sources=offered_sources,
                        shortlist_calls=shortlist_calls,
                        trace=trace,
                    )
                    await _notify(f"Композитор: подборка прозвищ #{shortlist_calls}")
                    messages.append(make_tool_result_message(tool_call.call_id, payload))
                elif tool_call.name == _SUBMIT_DIGEST_TOOL_NAME:
                    submitted, err = _validate_submitted_digest(
                        arguments=tool_call.arguments,
                        offered_sources=offered_sources,
                        include_nickname=include_nickname,
                    )
                    if submitted is not None:
                        ready_msg = (
                            f"Дайджест готов · прозвище «{submitted.display_word}»"
                            if submitted.display_word
                            else "Дайджест готов"
                        )
                        await _notify(ready_msg)
                        return submitted, tuple(sorted(already_offered))
                    logger.warning("Composer submit_digest rejected on step {}: {}", step, err)
                    messages.append(
                        make_tool_result_message(tool_call.call_id, {"error": err})
                    )
                else:
                    messages.append(
                        make_tool_result_message(
                            tool_call.call_id,
                            {"error": f"Unknown tool '{tool_call.name}'"},
                        )
                    )

        msg = f"Composer failed to submit a valid digest within {max_steps} steps"
        raise DigestGenerationError(msg)

    async def _generate_digest_content(
        self,
        *,
        slot_id: str,
        slot_label: str,
        reference_local_dt: datetime,
        modifier_ids: Sequence[str],
        on_progress: Callable[[str], Awaitable[None]] | None,
    ) -> _GeneratedDigest:
        trace = DigestTraceRecorder()
        now_utc = datetime.now(UTC)
        local_today = reference_local_dt.date()

        async def _notify(text: str) -> None:
            trace.record_step(text)
            if on_progress is not None:
                await on_progress(text)

        async with self._session_factory() as session:
            repo = SunshineRepository(session)
            since_utc = now_utc - timedelta(days=self._settings.digest.history_context_days)
            recent_digests = await repo.list_digests_since(since_utc)
            cooldown_words = await repo.get_recent_shortlist_words(
                ref_date=local_today,
                cooldown_days=_SHORTLIST_COOLDOWN_DAYS,
            )

        sampler_state = (
            build_sampler_state(
                digests=recent_digests,
                cooldown_words=cooldown_words,
                space=self._space,
                now_utc=now_utc,
            )
            if self._space is not None
            else SamplerState(
                shown_indices=(),
                shown_age_days=(),
                likes=(),
                dislikes=(),
                session_excluded=frozenset(),
            )
        )
        history = parse_digest_history([item.weather_json for item in recent_digests])

        adapters = self._registry.resolve(modifier_ids)
        if not adapters:
            msg = "No registered modifiers selected for digest generation"
            raise DigestGenerationError(msg)

        bus = ArtifactBus()
        ctx = PipelineContext(
            slot_id=slot_id,
            slot_label=slot_label,
            reference_local_dt=reference_local_dt,
            bus=bus,
            subagent=self._subagent,
            history=history,
            session_factory=self._session_factory,
            on_progress=_notify,
            on_llm_call=trace.record_llm_call,
        )
        await _notify(
            "Запуск DAG (" + ", ".join(adapter.title_ru for adapter in adapters) + ")…"
        )
        dag_report = await run_modifier_dag(adapters, ctx)
        briefs = bus.get(COMPOSER_BRIEFS)
        sections = bus.get(RICH_SECTIONS)
        history_tags = bus.get(HISTORY_TAGS)

        summary_labels = [brief.summary_label for brief in briefs if brief.summary_label]
        if summary_labels:
            await _notify("Модификаторы: " + ", ".join(summary_labels))

        include_nickname = "nickname" in dag_report.succeeded_ids
        system_prompt = await self._load_composer_prompt()
        user_prompt = _format_composer_user_prompt(
            slot_label=slot_label,
            reference_local_dt=reference_local_dt,
            briefs=briefs,
            sections=sections,
            include_nickname=include_nickname,
        )
        submitted, offered_words = await self._run_composer_loop(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            sampler_state=sampler_state,
            include_nickname=include_nickname,
            trace=trace,
            on_progress=on_progress,
        )
        rich_message = build_rich_digest(submitted.html_text, sections)
        preview_html = strip_section_markers(submitted.html_text)
        weather_json = serialize_run_metadata(
            modifier_ids=dag_report.succeeded_ids,
            history_tags=history_tags,
        )
        return _GeneratedDigest(
            slot_id=slot_id,
            slot_label=slot_label,
            base_word=submitted.base_word,
            display_word=submitted.display_word,
            word_source=submitted.word_source,
            preview_html=preview_html,
            rich_message=rich_message,
            weather_json=weather_json,
            offered_words=offered_words,
            modifier_ids=dag_report.succeeded_ids,
            trace=trace.snapshot(),
            slot_time_label=reference_local_dt.strftime("%H:%M"),
        )

    async def _persist_digest_record(
        self,
        *,
        owner_user_id: int,
        generated: _GeneratedDigest,
        local_today: date,
    ) -> int:
        async with self._session_factory() as session:
            repo = SunshineRepository(session)
            record = await repo.create_digest(
                user_id=owner_user_id,
                slot_id=generated.slot_id,
                base_word=generated.base_word,
                display_word=generated.display_word,
                word_source=generated.word_source,
                html_text=generated.preview_html,
                weather_json=generated.weather_json,
            )
            if generated.offered_words:
                await repo.log_shortlist(local_today, list(generated.offered_words))
            await session.commit()
            return record.id

    async def _deliver_prod_to_recipient(
        self,
        *,
        recipient: _DigestRecipient,
        digest_id: int,
        generated: _GeneratedDigest,
    ) -> None:
        l10n = self._screen_manager.lexicon_for(recipient.lang)
        reply_markup = (
            digest_reaction_kb(
                l10n,
                digest_id=digest_id,
                is_admin=recipient.is_admin,
            )
            if generated.base_word
            else plain_digest_kb(l10n, is_admin=recipient.is_admin)
        )
        sent = await self._screen_manager.send_rich_notice(
            chat_id=recipient.telegram_id,
            rich_message=generated.rich_message,
            reply_markup=reply_markup,
        )
        if sent is None:
            logger.warning("Rich digest delivery skipped/blocked for chat {}", recipient.telegram_id)
            return

        async with self._session_factory() as session:
            repo = SunshineRepository(session)
            await repo.record_delivery(
                digest_id=digest_id,
                chat_id=recipient.telegram_id,
                message_id=sent.message_id,
                is_admin=recipient.is_admin,
                lang=recipient.lang,
            )
            await session.commit()

    async def _send_admin_trace(
        self,
        *,
        admin_telegram_id: int,
        lang: str,
        generated: _GeneratedDigest,
        is_test: bool,
    ) -> None:
        l10n = self._screen_manager.lexicon_for(lang)
        trace_html = format_admin_trace_html(
            l10n=l10n,
            slot_label=generated.slot_label,
            is_test=is_test,
            base_word=generated.base_word,
            display_word=generated.display_word,
            word_source=generated.word_source,
            trace=generated.trace,
            slot_time_label=generated.slot_time_label,
        )
        await self._screen_manager.send_notice(
            chat_id=admin_telegram_id,
            text=trace_html,
        )

    async def generate_test_digest(
        self,
        admin_telegram_id: int,
        *,
        modifier_ids: Sequence[str] | None = None,
        slot_id: str | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> DigestDeliveryResult:
        """Dry-run admin test digest delivered strictly via `SendRichMessage` (0 DB writes)."""
        started = time.monotonic()
        slot = self._settings.digest.get_slot(slot_id) if slot_id is not None else None
        reference_local_dt = self.resolve_reference_time(slot)
        resolved_slot_id = slot.id if slot is not None else "custom_test"
        resolved_label = slot.label if slot is not None else "Тестовый конструктор"

        if modifier_ids is not None:
            active_ids: tuple[str, ...] = tuple(modifier_ids)
        elif slot is not None:
            active_ids = self._registry.select_for_slot(
                required=slot.required,
                random_pool=slot.random_pool,
                random_min=slot.random_min,
                random_max=slot.random_max,
                recent_sets=(),
            )
        else:
            active_ids = self.default_test_modifier_ids()

        generated = await self._generate_digest_content(
            slot_id=resolved_slot_id,
            slot_label=resolved_label,
            reference_local_dt=reference_local_dt,
            modifier_ids=active_ids,
            on_progress=on_progress,
        )

        async with self._session_factory() as session:
            user_repo = UserRepository(session)
            admin_user = await user_repo.get_by_telegram_id(admin_telegram_id)
            lang = admin_user.lang if admin_user is not None else self._settings.telegram.default_language

        l10n = self._screen_manager.lexicon_for(lang)
        await self._screen_manager.send_rich_notice(
            chat_id=admin_telegram_id,
            rich_message=generated.rich_message,
            reply_markup=test_digest_result_kb(l10n),
        )
        return DigestDeliveryResult(
            digest_id=None,
            slot_id=generated.slot_id,
            slot_label=generated.slot_label,
            base_word=generated.base_word,
            display_word=generated.display_word,
            word_source=generated.word_source,
            elapsed_sec=round(time.monotonic() - started, 1),
            trace=generated.trace,
            slot_time_label=generated.slot_time_label,
            modifier_ids=generated.modifier_ids,
        )

    async def _resolve_scheduled_recipients(self) -> list[_DigestRecipient]:
        async with self._session_factory() as session:
            user_repo = UserRepository(session)
            active_users = await user_repo.list_active_recipients()
            return [
                _DigestRecipient(
                    user_id=user.id,
                    telegram_id=user.telegram_id,
                    lang=user.lang,
                    is_admin=user.is_admin,
                )
                for user in active_users
            ]

    async def run_scheduled_digest(self, slot_id: str) -> None:
        """Executes a configured cron slot and delivers one shared Rich Message to all recipients."""
        slot = self._settings.digest.get_slot(slot_id)
        if slot is None:
            logger.error("Scheduled digest slot '{}' not found in settings.digest.slots", slot_id)
            return

        recipients = await self._resolve_scheduled_recipients()
        if not recipients:
            logger.warning("Scheduled digest slot '{}' skipped: no active users", slot.id)
            return

        reference_local_dt = self.resolve_reference_time(slot)
        local_today = reference_local_dt.date()

        async with self._session_factory() as session:
            repo = SunshineRepository(session)
            since_utc = datetime.now(UTC) - timedelta(
                days=self._settings.digest.history_context_days
            )
            recent_digests = await repo.list_digests_since(since_utc)

        history = parse_digest_history([item.weather_json for item in recent_digests])
        same_day_excluded = _collect_same_day_excluded_modifiers(
            recent_digests,
            excluded_slots=frozenset(slot.exclude_same_day_from),
            local_today=local_today,
            settings=self._settings,
        )
        modifier_ids = self._registry.select_for_slot(
            required=slot.required,
            random_pool=slot.random_pool,
            random_min=slot.random_min,
            random_max=slot.random_max,
            recent_sets=history.recent_modifier_sets,
            exclude_ids=same_day_excluded,
        )

        generated = await self._generate_digest_content(
            slot_id=slot.id,
            slot_label=slot.label,
            reference_local_dt=reference_local_dt,
            modifier_ids=modifier_ids,
            on_progress=None,
        )
        owner = next((r for r in recipients if not r.is_admin), recipients[0])
        digest_id = await self._persist_digest_record(
            owner_user_id=owner.user_id,
            generated=generated,
            local_today=local_today,
        )
        for recipient in recipients:
            await self._deliver_prod_to_recipient(
                recipient=recipient,
                digest_id=digest_id,
                generated=generated,
            )
            if recipient.is_admin:
                await self._send_admin_trace(
                    admin_telegram_id=recipient.telegram_id,
                    lang=recipient.lang,
                    generated=generated,
                    is_test=False,
                )
        logger.info(
            "Scheduled digest slot='{}' id={} delivered to {} recipients (word='{}', modifiers={})",
            slot.id,
            digest_id,
            len(recipients),
            generated.display_word,
            generated.modifier_ids,
        )
