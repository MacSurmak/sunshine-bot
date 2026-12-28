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

from bot_core.application.daily_planner import PlannedDigest, build_daily_plan
from bot_core.application.digest_trace import (
    DigestTraceRecorder,
    TraceSnapshot,
    format_admin_trace_html,
)
from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    HISTORY_TAGS,
    NICKNAME_SELECTIONS,
    RICH_SECTIONS,
    ComposerBrief,
    RichSection,
    parse_digest_history,
    serialize_run_metadata,
)
from bot_core.application.pipeline.bus import ArtifactBus, run_modifier_dag
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.registry import ModifierDescriptor, ModifierRegistry
from bot_core.application.pipeline.rich_builder import (
    ComposedBlock,
    ComposedDigest,
    build_rich_digest,
    render_composed_digest_html,
)
from bot_core.application.pipeline.subagent import SubagentRunner
from bot_core.config.settings import ModifierPlacement, Settings
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue, format_russian_date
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
from bot_core.infrastructure.prompts.loader import PromptLoader, PromptLoadError
from bot_core.presentation.keyboards.sunshine_kb import (
    digest_reaction_kb,
    plain_digest_kb,
    test_digest_result_kb,
)
from bot_core.presentation.messaging.screen_manager import ScreenManager

_COMPOSER_PROMPT_NAME: Final[str] = "composer"
_TRANSIENT_LLM_RETRIES: Final[int] = 1
_MIN_DIGEST_TEXT_CHARS: Final[int] = 60

_ALLOWED_HTML_TAGS: Final[frozenset[str]] = frozenset({"b", "i", "u", "s", "code", "tg-spoiler"})
_TAG_ALIASES: Final[MappingProxyType[str, str]] = MappingProxyType(
    {"strong": "b", "em": "i", "strike": "s", "del": "s"}
)
_SELF_CLOSING_BREAKS: Final[frozenset[str]] = frozenset({"br", "hr"})
_BLOCK_BREAK_TAGS: Final[frozenset[str]] = frozenset({"p", "div"})

_SUBMIT_DIGEST_TOOL_NAME: Final[str] = "submit_digest"


def _build_composer_tools(*, available_section_ids: Sequence[str] = ()) -> tuple[ToolSchema, ...]:
    """Builds the structured `submit_digest` tool schema for the composer LLM loop."""
    sec_hint = (
        f" Доступные ID: {', '.join(available_section_ids)}."
        if available_section_ids
        else " Сейчас визуальных секций нет — передавай null."
    )
    submit_schema: ToolSchema = {
        "type": "function",
        "function": {
            "name": _SUBMIT_DIGEST_TOOL_NAME,
            "description": "Submit the final structured Russian digest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "greeting": {
                        "type": "string",
                        "description": (
                            "Короткое тёплое приветствие (первый абзац) с базовой строчной "
                            "разметкой Telegram HTML (<b>, <i>, <u>, <s>, <code>)."
                        ),
                    },
                    "blocks": {
                        "type": "array",
                        "minItems": 1,
                        "description": (
                            "Упорядоченный список смысловых блоков дайджеста (каждая тема — "
                            "отдельный элемент массива; разделители между ними ставит система)."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "description": (
                                        "Текст смыслового блока с базовой строчной разметкой "
                                        "Telegram HTML (<b>, <i>, <u>, <s>, <code>)."
                                    ),
                                },
                                "section_id": {
                                    "type": ["string", "null"],
                                    "description": (
                                        "ID готовой визуальной секции, прикрепляемой сразу под этим "
                                        f"блоком, либо null.{sec_hint}"
                                    ),
                                },
                            },
                            "required": ["text"],
                        },
                    },
                    "closing": {
                        "type": "string",
                        "description": "Короткая тёплая финальная фраза в конце письма.",
                    },
                },
                "required": ["greeting", "blocks", "closing"],
            },
        },
    }
    return (submit_schema,)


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


def _format_composer_user_prompt(
    *,
    reference_local_dt: datetime,
    briefs: Sequence[ComposerBrief],
    sections: Sequence[RichSection],
) -> str:
    """Assembles the clean, past-text-free factual user prompt for `DigestComposer`."""
    date_ru = format_russian_date(reference_local_dt.date())
    time_str = reference_local_dt.strftime("%H:%M")
    lines: list[str] = [
        f"Дата и время: {date_ru}, {time_str}",
        "",
    ]
    ordered_briefs = sorted(briefs, key=lambda item: item.priority)
    for brief in ordered_briefs:
        lines.append(f"## {brief.heading}")
        lines.append(brief.body)
        lines.append("")

    if sections:
        lines.append("## Готовые визуальные секции (укажи каждый section_id ровно один раз в нужном блоке массива blocks)")
        for sec in sections:
            lines.append(f"- {sec.section_id} — {sec.title}")
        lines.append("")

    lines.append(
        "Сплети все факты в цельное живое письмо "
        "без упоминания служебных названий рубрик и отправь его через `submit_digest`."
    )
    return "\n".join(lines)


def _check_digest_body(plain: str) -> str | None:
    """Validates minimum length and masculine first-person consistency of sanitized digest HTML."""
    if len(plain) < _MIN_DIGEST_TEXT_CHARS:
        return "Digest text is too short; write a complete warm digest covering all active blocks."
    plain_no_tags = re.sub(r"<[^>]+>", "", plain)
    gender_match = _FIRST_PERSON_FEMININE_RE.search(plain_no_tags)
    if gender_match is not None:
        slip = gender_match.group(0).strip()
        return (
            f"First-person feminine gender slip detected ('{slip}'). "
            "Author is strictly masculine first-person; rewrite the verb in masculine form and resubmit."
        )
    return None


def _validate_block_section_id(
    raw_sec: JsonValue,
    *,
    idx: int,
    available_section_ids: frozenset[str],
    seen_sections: set[str],
) -> tuple[str | None, str]:
    if raw_sec is None:
        return None, ""
    if not isinstance(raw_sec, str) or not raw_sec.strip():
        return None, f"blocks[{idx}].section_id must be a string or null."
    sec_id = raw_sec.strip()
    if not available_section_ids:
        return None, f"No visual sections are available for this digest; pass section_id=null (got '{sec_id}')."
    if sec_id not in available_section_ids:
        allowed = ", ".join(sorted(available_section_ids))
        return None, f"Unknown section_id '{sec_id}'. Allowed: {allowed}."
    if sec_id in seen_sections:
        return None, f"Duplicate section_id '{sec_id}'; attach each section at most once."
    seen_sections.add(sec_id)
    return sec_id, ""


def _parse_submitted_blocks(
    raw_blocks: JsonValue,
    available_section_ids: frozenset[str],
) -> tuple[tuple[ComposedBlock, ...] | None, str]:
    if not isinstance(raw_blocks, list) or not raw_blocks:
        return None, "blocks must be a non-empty array of {text, section_id} objects."
    parsed: list[ComposedBlock] = []
    seen_sections: set[str] = set()
    for idx, item in enumerate(raw_blocks):
        if not isinstance(item, dict):
            return None, f"blocks[{idx}] must be an object with 'text'."
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            return None, f"blocks[{idx}].text must be a non-empty string."
        sec_id, sec_err = _validate_block_section_id(
            item.get("section_id"),
            idx=idx,
            available_section_ids=available_section_ids,
            seen_sections=seen_sections,
        )
        if sec_err:
            return None, sec_err
        parsed.append(ComposedBlock(text=sanitize_telegram_html(raw_text), section_id=sec_id))

    missing = sorted(available_section_ids - seen_sections)
    if missing:
        return None, f"Missing required section_id(s): {', '.join(missing)}. Attach every provided section_id to its block."
    return tuple(parsed), ""


def _validate_submitted_digest(
    *,
    arguments: dict[str, JsonValue],
    available_section_ids: frozenset[str] = frozenset(),
) -> tuple[ComposedDigest | None, str]:
    raw_greeting = arguments.get("greeting")
    raw_closing = arguments.get("closing")
    if not isinstance(raw_greeting, str) or not raw_greeting.strip():
        return None, "greeting must be a non-empty string."
    if not isinstance(raw_closing, str) or not raw_closing.strip():
        return None, "closing must be a non-empty string."

    blocks, block_err = _parse_submitted_blocks(arguments.get("blocks"), available_section_ids)
    if blocks is None:
        return None, block_err

    composed = ComposedDigest(
        greeting=sanitize_telegram_html(raw_greeting),
        blocks=blocks,
        closing=sanitize_telegram_html(raw_closing),
    )
    body_err = _check_digest_body(render_composed_digest_html(composed))
    if body_err is not None:
        return None, body_err
    return composed, ""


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
    ) -> None:
        self._session_factory = session_factory
        self._llm = llm_client
        self._prompts = prompt_loader
        self._screen_manager = screen_manager
        self._settings = settings
        self._registry = registry
        self._subagent = subagent_runner

    def registered_modifiers(self) -> tuple[ModifierDescriptor, ...]:
        """Returns UI metadata for all registered DAG modifiers."""
        return self._registry.descriptors()

    def default_test_modifier_ids(self) -> tuple[str, ...]:
        """Returns default checked modifiers for the admin test checklist UI."""
        available = set(self._registry.all_ids())
        defaults = [
            mod_id
            for mod_id, policy in self._settings.digest.modifiers.items()
            if mod_id in available and policy.required and policy.placement in (ModifierPlacement.FIRST, ModifierPlacement.EVERY)
        ]
        if not defaults:
            defaults = list(self._registry.all_ids()[:2])
        return tuple(defaults)

    def pick_random_test_modifier_ids(self) -> tuple[str, ...]:
        """Picks a fresh random valid modifier set from a freshly simulated daily plan."""
        now_local = datetime.now(self._settings.tz)
        plan = build_daily_plan(
            plan_date=now_local.date(),
            tz=self._settings.tz,
            settings=self._settings.digest,
            registered_ids=frozenset(self._registry.all_ids()),
        )
        if not plan.entries:
            return self.default_test_modifier_ids()
        chosen = plan.entries[secrets.randbelow(len(plan.entries))]
        return chosen.modifier_ids

    def modifier_title(self, mod_id: str) -> str:
        """Returns the human-readable Russian title for `mod_id`."""
        return self._registry.title_for(mod_id)

    async def recent_modifier_sets(self) -> tuple[frozenset[str], ...]:
        """Returns recent delivered modifier sets for daily-planner anti-repeat weighting."""
        async with self._session_factory() as session:
            repo = SunshineRepository(session)
            since_utc = datetime.now(UTC) - timedelta(
                days=self._settings.digest.history_context_days
            )
            recent_digests = await repo.list_digests_since(since_utc)
        history = parse_digest_history([item.weather_json for item in recent_digests])
        return history.recent_modifier_sets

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

    async def _run_composer_loop(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        available_section_ids: tuple[str, ...],
        trace: DigestTraceRecorder,
        on_progress: Callable[[str], Awaitable[None]] | None,
    ) -> ComposedDigest:
        tools = _build_composer_tools(available_section_ids=available_section_ids)
        section_id_set = frozenset(available_section_ids)
        messages: list[ChatMessage] = [
            {"role": "system", "content": system_prompt},
            make_user_message(user_prompt),
        ]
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
                messages.append(
                    make_user_message("Отправь готовый текст через инструмент `submit_digest`.")
                )
                continue

            for tool_call in response.tool_calls:
                if tool_call.name == _SUBMIT_DIGEST_TOOL_NAME:
                    composed, err = _validate_submitted_digest(
                        arguments=tool_call.arguments,
                        available_section_ids=section_id_set,
                    )
                    if composed is not None:
                        await _notify("Дайджест готов")
                        return composed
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
        is_dry_run: bool = False,
    ) -> _GeneratedDigest:
        trace = DigestTraceRecorder()
        now_utc = datetime.now(UTC)

        async def _notify(text: str) -> None:
            trace.record_step(text)
            if on_progress is not None:
                await on_progress(text)

        async with self._session_factory() as session:
            repo = SunshineRepository(session)
            since_utc = now_utc - timedelta(days=self._settings.digest.history_context_days)
            recent_digests = await repo.list_digests_since(since_utc)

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
            is_dry_run=is_dry_run,
        )
        await _notify(
            "Запуск DAG (" + ", ".join(adapter.title_ru for adapter in adapters) + ")…"
        )
        dag_report = await run_modifier_dag(adapters, ctx)
        briefs = bus.get(COMPOSER_BRIEFS)
        sections = bus.get(RICH_SECTIONS)
        history_tags = bus.get(HISTORY_TAGS)
        nicknames = bus.get(NICKNAME_SELECTIONS)

        for nick in nicknames:
            for batch_idx, batch_items in enumerate(nick.batches, start=1):
                trace.record_shortlist_batch(batch_index=batch_idx, items=batch_items)

        summary_labels = [brief.summary_label for brief in briefs if brief.summary_label]
        if summary_labels:
            await _notify("Модификаторы: " + ", ".join(summary_labels))

        system_prompt = await self._load_composer_prompt()
        user_prompt = _format_composer_user_prompt(
            reference_local_dt=reference_local_dt,
            briefs=briefs,
            sections=sections,
        )
        composed = await self._run_composer_loop(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            available_section_ids=tuple(sec.section_id for sec in sections),
            trace=trace,
            on_progress=on_progress,
        )
        rich_message = build_rich_digest(composed, sections)
        preview_html = render_composed_digest_html(composed)
        weather_json = serialize_run_metadata(
            modifier_ids=dag_report.succeeded_ids,
            history_tags=history_tags,
        )
        selected_nick = nicknames[0] if nicknames else None
        return _GeneratedDigest(
            slot_id=slot_id,
            slot_label=slot_label,
            base_word=selected_nick.base_word if selected_nick is not None else "",
            display_word=selected_nick.display_word if selected_nick is not None else "",
            word_source=selected_nick.word_source if selected_nick is not None else "none",
            preview_html=preview_html,
            rich_message=rich_message,
            weather_json=weather_json,
            offered_words=selected_nick.offered_words if selected_nick is not None else (),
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
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> DigestDeliveryResult:
        """Dry-run admin test digest delivered strictly via `SendRichMessage` (0 DB writes)."""
        started = time.monotonic()
        reference_local_dt = datetime.now(self._settings.tz)
        active_ids: tuple[str, ...] = (
            tuple(modifier_ids) if modifier_ids is not None else self.default_test_modifier_ids()
        )
        generated = await self._generate_digest_content(
            slot_id="custom_test",
            slot_label="Тестовый конструктор",
            reference_local_dt=reference_local_dt,
            modifier_ids=active_ids,
            on_progress=on_progress,
            is_dry_run=True,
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

    async def run_planned_digest(self, planned: PlannedDigest) -> None:
        """Executes a pre-planned digest entry and delivers one shared Rich Message to all recipients."""
        recipients = await self._resolve_scheduled_recipients()
        if not recipients:
            logger.warning("Planned digest '{}' skipped: no active users", planned.slot_id)
            return

        reference_local_dt = planned.run_at.astimezone(self._settings.tz)
        local_today = reference_local_dt.date()

        generated = await self._generate_digest_content(
            slot_id=planned.slot_id,
            slot_label=planned.label,
            reference_local_dt=reference_local_dt,
            modifier_ids=planned.modifier_ids,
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
            "Planned digest '{}' id={} delivered to {} recipients (word='{}', modifiers={})",
            planned.slot_id,
            digest_id,
            len(recipients),
            generated.display_word,
            generated.modifier_ids,
        )
