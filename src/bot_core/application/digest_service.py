"""Single-agent morning/evening digest service with unified city telemetry and admin tracing.

Responsibility:
    Coordinates:
    1. Modifier selection FIRST (`ModifierOrchestrator`, excluding same-day morning
       modifiers on evening runs to prevent topic duplication).
    2. Unified city list assembly (`SavedPlace` + optional `world_city` + optional
       `immich_memory` city) and concurrent equal telemetry collection (today's weather
       or tomorrow's forecast, AQI, daylight delta, and 30-year climate anomaly for ALL
       cities when active, plus planetary NOAA Kp-index).
    3. Recent digest history & active `ContextNote` loading.
    4. Single-pass KV-cache-friendly agent loop over ONE static system prompt
       (`prompts/digest_agent.md`) with blind nickname sampling, SearXNG web search,
       and final `submit_digest(base_word, display_word, html_text)`.
    5. Detailed admin trace collection (`DigestTraceCollector`) delivered strictly to
       admin chats for both scheduled broadcasts and zero-persistence dry-run tests.

Invariants:
    - Zero hardcoded prompts in Python; the single system prompt lives in `prompts/digest_agent.md`.
    - Test runs (`generate_test_digest`) NEVER write to `daily_digests`, `digest_deliveries`,
      or `shortlist_logs`, and use the configured slot time on today's real date.
    - Sanitizes Telegram HTML before persisting or sending.
    - Validates `base_word` strictly against words offered by `get_nickname_candidates`.
    - Fails fast with `DigestGenerationError` if the agent or prompt loader fails.

Dependencies:
    asyncio, dataclasses, datetime, html.parser, json, re, secrets, typing, loguru,
    sqlalchemy, bot_core.application.*, bot_core.config.settings, bot_core.domain.*,
    bot_core.infrastructure.*, bot_core.presentation.*.

Extension Point:
    Add new agent tools directly to `_resolve_agent_tools` and `_run_agent_loop`.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
import secrets
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from typing import Final

from aiogram.exceptions import TelegramAPIError
from aiogram.types import BufferedInputFile
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.application.city_telemetry import (
    UnifiedWeatherContext,
    build_unified_city_targets,
    collect_unified_weather_context,
)
from bot_core.application.digest_trace import (
    DigestTraceCollector,
    ProgressCallback,
    TraceSnapshot,
    format_admin_trace_html,
)
from bot_core.application.modifier_orchestrator import (
    DigestPhoto,
    ModifierBundle,
    ModifierKind,
    ModifierOrchestrator,
    extract_recent_modifier_sets,
)
from bot_core.config.settings import Settings
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import MONTHS_GENITIVE_RU, WEEKDAYS_RU, JsonValue
from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestReaction,
    DigestType,
)
from bot_core.infrastructure.clients.geo import GeoTelemetryClient
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    LlmResponse,
    OpenWebUiClient,
    ToolSchema,
    make_tool_result_message,
    make_user_message,
)
from bot_core.infrastructure.clients.modifiers import ClimateAnomalyClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient
from bot_core.infrastructure.clients.searxng import SearxngClient, SearxngClientError
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    DISLIKE_WEIGHT,
    HEART_WEIGHT,
    LAUGH_WEIGHT,
    NicknameSpace,
    ReactionRecord,
    SamplerConfig,
    SamplerError,
    SamplerState,
    make_sampler_config,
    sample_blind_shortlist,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.keyboards.sunshine_kb import digest_reaction_kb, test_digest_kb
from bot_core.presentation.messaging.screen_manager import ScreenManager

_MAX_RESAMPLE_CALLS: Final[int] = 3
_MAX_WEB_SEARCH_CALLS: Final[int] = 6
_MAX_LLM_CALL_ATTEMPTS: Final[int] = 3
_MAX_AGENT_RUN_ATTEMPTS: Final[int] = 2
_RETRY_BACKOFF_BASE_SEC: Final[float] = 1.5
_MISSING_TOOL_NUDGE: Final[str] = (
    "Не отвечай обычным текстом: вызови нужный инструмент и передай готовый дайджест через submit_digest."
)
_SAMPLER_HISTORY_DAYS: Final[int] = 180
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_SECONDS_PER_DAY: Final[float] = 86400.0
_RAG_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"\s*\[\d+\]")
_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*```(?:html)?\s*\n(.*?)\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
_BR_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<br\s*/?>", re.IGNORECASE)
_P_CLOSE_RE: Final[re.Pattern[str]] = re.compile(r"</p\s*>", re.IGNORECASE)
_P_OPEN_RE: Final[re.Pattern[str]] = re.compile(r"<p(?:\s[^>]*)?>", re.IGNORECASE)
_MD_BOLD_RE: Final[re.Pattern[str]] = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_MULTI_NEWLINE_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")
_ALLOWED_TG_TAGS: Final[frozenset[str]] = frozenset(
    {"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre"}
)
_AGENT_PROMPT_NAME: Final[str] = "digest_agent"

_SEASONS_RU: Final[tuple[str, ...]] = (
    "зима",
    "зима",
    "весна",
    "весна",
    "весна",
    "лето",
    "лето",
    "лето",
    "осень",
    "осень",
    "осень",
    "зима",
)
_SEARCH_QUERY_PREVIEW_CHARS: Final[int] = 50

_CORE_AGENT_TOOLS: Final[tuple[ToolSchema, ...]] = (
    {
        "type": "function",
        "function": {
            "name": "get_nickname_candidates",
            "description": (
                "Возвращает 30 русских существительных-кандидатов для прозвища. "
                "Можно вызвать до 3 раз, если нужна свежая подборка."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_digest",
            "description": (
                "Передаёт выбранное прозвище и готовый финальный текст дайджеста "
                "в формате Telegram HTML."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_word": {
                        "type": "string",
                        "description": (
                            "Точное исходное существительное из get_nickname_candidates без изменений."
                        ),
                    },
                    "display_word": {
                        "type": "string",
                        "description": (
                            "Форма прозвища для обращения (строго существительное, "
                            "запрещено превращать существительное в прилагательное)."
                        ),
                    },
                    "html_text": {
                        "type": "string",
                        "description": (
                            "Готовый текст сообщения на русском языке с базовой строчной "
                            "разметкой Telegram HTML (читаемые абзацы, без искусственного лимита слов)."
                        ),
                    },
                },
                "required": ["base_word", "display_word", "html_text"],
                "additionalProperties": False,
            },
        },
    },
)

_SEARCH_WEB_TOOLS: Final[tuple[ToolSchema, ...]] = (
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Выполняет быстрый веб-поиск через локальный SearXNG и возвращает короткие "
                "сниппеты (заголовок, ссылка, фрагмент). Используй, чтобы самостоятельно найти "
                "или перепроверить факт о точке мира, историческом событии или научной новости."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Короткий точный поисковый запрос.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
)


class DigestGenerationError(BotCoreError):
    """Raised when the single-agent digest loop fails to produce a valid digest."""


@dataclass(frozen=True)
class DigestDeliveryResult:
    """Structured outcome of generating and sending a digest (prod or dry-run test)."""

    digest_id: int
    digest_type: DigestType
    base_word: str
    display_word: str
    word_source: str
    html_text: str
    trace: TraceSnapshot
    slot_time_label: str


@dataclass(frozen=True)
class _SubmittedDigest:
    """Validated digest returned by the single-agent loop via `submit_digest`."""

    base_word: str
    display_word: str
    word_source: str
    html_text: str


@dataclass(frozen=True)
class _DigestRecipient:
    """Detached snapshot of an active user receiving a generated digest."""

    user_id: int
    telegram_id: int
    lang: str
    is_admin: bool


@dataclass(frozen=True)
class _GeneratedDigest:
    """Generated digest content ready for optional persistence and delivery."""

    local_now: datetime
    digest_type: DigestType
    base_word: str
    display_word: str
    word_source: str
    html_text: str
    offered_batches: tuple[tuple[str, ...], ...]
    weather_json: str
    deliver_photo: DigestPhoto | None
    trace: TraceSnapshot


class _TelegramHtmlSanitizer(HTMLParser):
    """Strips unsupported HTML tags and balances allowed Telegram inline tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._chunks: list[str] = []
        self._stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lowered = tag.lower()
        if lowered in _ALLOWED_TG_TAGS:
            self._chunks.append(f"<{lowered}>")
            self._stack.append(lowered)

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered not in _ALLOWED_TG_TAGS or lowered not in self._stack:
            return
        while self._stack:
            top = self._stack.pop()
            self._chunks.append(f"</{top}>")
            if top == lowered:
                break

    def handle_data(self, data: str) -> None:
        self._chunks.append(html.escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        self._chunks.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._chunks.append(f"&#{name};")

    def finish(self) -> str:
        while self._stack:
            self._chunks.append(f"</{self._stack.pop()}>")
        return "".join(self._chunks)


def sanitize_telegram_html(raw_text: str) -> str:
    """Normalizes LLM HTML output into safe Telegram HTML without RAG markers or stray tags."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match is not None:
        text = fence_match.group(1).strip()

    text = _RAG_CITATION_RE.sub("", text)
    text = _BR_TAG_RE.sub("\n", text)
    text = _P_CLOSE_RE.sub("\n\n", text)
    text = _P_OPEN_RE.sub("", text)
    text = _MD_BOLD_RE.sub(r"<b>\1</b>", text)

    parser = _TelegramHtmlSanitizer()
    parser.feed(text)
    parser.close()
    cleaned = parser.finish()
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _ensure_utc(value: datetime) -> datetime:
    """Normalizes naive datetimes to UTC so `.astimezone(...)` never uses host local TZ."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _reaction_weight_for(reaction: str) -> float:
    if reaction == DigestReaction.HEART.value:
        return HEART_WEIGHT
    if reaction == DigestReaction.LAUGH.value:
        return LAUGH_WEIGHT
    if reaction == DigestReaction.DISLIKE.value:
        return DISLIKE_WEIGHT
    return 0.0


def build_sampler_state(
    *,
    digests: list[DailyDigest],
    recent_shortlist_words: Collection[str],
    space: NicknameSpace,
    now_utc: datetime,
) -> SamplerState:
    """Projects DB digest history and 3-day shortlist logs into a pure `SamplerState`."""
    shown_indices: list[int] = []
    shown_ages: list[float] = []
    likes: list[ReactionRecord] = []
    dislikes: list[ReactionRecord] = []

    for digest in digests:
        idx = space.word_to_index.get(digest.base_word)
        if idx is None:
            continue
        created = _ensure_utc(digest.created_at)
        age_days = max(0.0, (now_utc - created).total_seconds() / _SECONDS_PER_DAY)
        shown_indices.append(idx)
        shown_ages.append(age_days)

        weight = digest.reaction_weight if digest.reaction_weight > 0.0 else _reaction_weight_for(digest.reaction)
        if digest.reaction in (DigestReaction.HEART.value, DigestReaction.LAUGH.value) and weight > 0.0:
            likes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))
        elif digest.reaction == DigestReaction.DISLIKE.value and weight > 0.0:
            dislikes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))

    excluded = frozenset(
        space.word_to_index[w] for w in recent_shortlist_words if w in space.word_to_index
    )
    return SamplerState(
        shown_indices=tuple(shown_indices),
        shown_age_days=tuple(shown_ages),
        likes=tuple(likes),
        dislikes=tuple(dislikes),
        session_excluded=excluded,
    )


def _extract_photo_bytes(modifier_bundle: ModifierBundle | None) -> bytes | None:
    if modifier_bundle is None or modifier_bundle.photo is None:
        return None
    return modifier_bundle.photo.image_bytes


def _format_search_query_preview(arguments: dict[str, JsonValue]) -> str:
    raw = arguments.get("query")
    if not isinstance(raw, str):
        return ""
    cleaned = " ".join(raw.split())
    if len(cleaned) <= _SEARCH_QUERY_PREVIEW_CHARS:
        return cleaned
    return f"{cleaned[:_SEARCH_QUERY_PREVIEW_CHARS]}…"


def _format_notes_lines(notes: list[ContextNote]) -> list[str]:
    """Formats active context notes; returns empty list when there are no notes."""
    if not notes:
        return []
    lines: list[str] = ["", "Активные заметки и напоминания (обязательно органично вплети):"]
    for note in notes:
        when_parts: list[str] = []
        if note.event_date is not None:
            note_weekday = WEEKDAYS_RU[note.event_date.weekday()]
            when_parts.append(f"{note.event_date.strftime('%d.%m.%Y')} ({note_weekday})")
        if note.event_time is not None:
            when_parts.append(note.event_time.strftime("%H:%M"))
        when_str = " ".join(when_parts) if when_parts else "актуально сейчас"
        lines.append(f"- [{when_str}] {note.summary}")
    return lines


def _format_recent_digests_lines(
    recent_digests: list[DailyDigest],
    *,
    local_now: datetime,
) -> list[str]:
    """Formats recent digests and reactions so the agent avoids repeating topics or openings."""
    if not recent_digests:
        return []
    local_today = local_now.date()
    local_tz = local_now.tzinfo
    lines: list[str] = ["", "Недавние дайджесты и реакции (не повторяй заходы, темы и формулировки):"]
    for item in recent_digests:
        slot_tag = "вечер" if item.digest_type == DigestType.EVENING.value else "утро"
        item_dt = (
            _ensure_utc(item.created_at).astimezone(local_tz)
            if local_tz is not None
            else _ensure_utc(item.created_at)
        )
        is_today = item_dt.date() == local_today
        today_prefix = "[СЕГОДНЯ УТРОМ — НЕ ПОВТОРЯЙ ЭТИ ТЕМЫ] " if (is_today and slot_tag == "утро") else ""
        snippet = " ".join(item.html_text.split())[:180]
        lines.append(
            f"- {today_prefix}[{slot_tag}] слово={item.display_word} ({item.base_word}), "
            f"реакция={item.reaction}: {snippet}"
        )
    return lines


def _format_factual_context(
    *,
    local_now: datetime,
    digest_type: DigestType,
    weather_ctx: UnifiedWeatherContext,
    notes: list[ContextNote],
    recent_digests: list[DailyDigest],
    modifier_bundle: ModifierBundle | None = None,
) -> str:
    """Assembles the clean Russian factual context for the single-pass digest agent."""
    weekday = WEEKDAYS_RU[local_now.weekday()]
    month_ru = MONTHS_GENITIVE_RU[local_now.month - 1]
    season_ru = _SEASONS_RU[local_now.month - 1]
    slot_ru = (
        "Вечерний выпуск (прогноз на завтра, без повторения утренних тем)"
        if digest_type is DigestType.EVENING
        else "Утренний выпуск (погода на сегодня и настрой на день)"
    )
    lines: list[str] = [
        f"Тип выпуска: {slot_ru}",
        (
            f"Текущая дата и время (МСК): {local_now.day} {month_ru} {local_now.year} "
            f"({weekday}, сезон: {season_ru}), {local_now.strftime('%H:%M')}"
        ),
        "",
    ]
    lines.extend(weather_ctx.format_prompt_lines())
    if modifier_bundle is not None:
        lines.extend(modifier_bundle.to_prompt_lines())
    lines.extend(_format_notes_lines(notes))
    lines.extend(_format_recent_digests_lines(recent_digests, local_now=local_now))
    return "\n".join(lines)


def _format_agent_user_prompt(
    *,
    factual_context: str,
    web_search_enabled: bool,
) -> str:
    """Wraps factual context with concise single-agent tool-calling instructions."""
    lines: list[str] = [factual_context]
    if web_search_enabled:
        lines.append("")
        lines.append(
            "Используй `search_web` для поиска и проверки фактов по выбранным модификаторам "
            "по правилам источников из системного промпта — без ссылок и сносок в тексте."
        )
    lines.append("")
    lines.append(
        "Вызови `get_nickname_candidates`, при необходимости найди факты через `search_web` "
        "и передай готовый дайджест вызовом `submit_digest`."
    )
    return "\n".join(lines)


def _validate_submitted_digest(
    arguments: dict[str, JsonValue],
    offered_sources: dict[str, str],
) -> tuple[_SubmittedDigest | None, str | None]:
    """Validates `submit_digest` tool arguments against the blind shortlist and Telegram HTML rules."""
    raw_base = arguments.get("base_word")
    raw_display = arguments.get("display_word")
    raw_html = arguments.get("html_text")
    if (
        not isinstance(raw_base, str)
        or not isinstance(raw_display, str)
        or not isinstance(raw_html, str)
        or not raw_html.strip()
    ):
        return None, "base_word, display_word и html_text должны быть непустыми строками"

    base_word = raw_base.strip()
    stripped_display = raw_display.strip()
    display_word = stripped_display if stripped_display else base_word
    if base_word not in offered_sources:
        return (
            None,
            f"Слово '{base_word}' отсутствует в списке get_nickname_candidates. "
            "Возьми точное слово из списка.",
        )
    cleaned_html = sanitize_telegram_html(raw_html)
    if not cleaned_html:
        return None, "Поле html_text оказалось пустым после очистки HTML. Передай готовый текст дайджеста."
    return (
        _SubmittedDigest(
            base_word=base_word,
            display_word=display_word,
            word_source=offered_sources[base_word],
            html_text=cleaned_html,
        ),
        None,
    )


def _extract_same_day_morning_modifiers(
    recent_digests: list[DailyDigest],
    *,
    local_today: date,
    settings: Settings,
) -> frozenset[ModifierKind]:
    """Returns modifier kinds already used in today's morning digest so evening never repeats them."""
    morning_blobs: list[str] = []
    for item in recent_digests:
        created_local = _ensure_utc(item.created_at).astimezone(settings.tz)
        if created_local.date() == local_today and item.digest_type == DigestType.MORNING.value:
            morning_blobs.append(item.weather_json)
    if not morning_blobs:
        return frozenset()
    sets = extract_recent_modifier_sets(morning_blobs)
    combined: set[ModifierKind] = set()
    for mod_set in sets:
        combined.update(mod_set)
    return frozenset(combined)


class DigestService:
    """Generates, persists, traces, and delivers morning/evening digests."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        weather_client: OpenWeatherClient,
        llm_client: OpenWebUiClient,
        prompt_loader: PromptLoader,
        screen_manager: ScreenManager,
        settings: Settings,
        nickname_space: NicknameSpace | None,
        geo_client: GeoTelemetryClient | None = None,
        searxng_client: SearxngClient | None = None,
        modifier_orchestrator: ModifierOrchestrator | None = None,
        climate_client: ClimateAnomalyClient | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._weather = weather_client
        self._llm = llm_client
        self._prompts = prompt_loader
        self._screen_manager = screen_manager
        self._settings = settings
        self._space = nickname_space
        self._geo = geo_client
        self._searxng = searxng_client
        self._modifiers = modifier_orchestrator
        self._climate = climate_client

    def resolve_reference_time(
        self,
        *,
        digest_type: DigestType,
        now_utc: datetime,
        use_slot_time: bool,
    ) -> datetime:
        """Returns real local clock for prod or real today's date + slot hour/minute for tests."""
        local_now = now_utc.astimezone(self._settings.tz)
        if not use_slot_time:
            return local_now
        if digest_type is DigestType.EVENING:
            return local_now.replace(
                hour=self._settings.digest.evening_hour,
                minute=self._settings.digest.evening_minute,
                second=0,
                microsecond=0,
            )
        return local_now.replace(
            hour=self._settings.digest.morning_hour,
            minute=self._settings.digest.morning_minute,
            second=0,
            microsecond=0,
        )

    async def _complete_with_retry(
        self,
        messages: list[ChatMessage],
        *,
        tools: tuple[ToolSchema, ...] | None,
        use_web_search: bool,
        use_knowledge: bool,
        l10n: LexiconSchema,
        trace: DigestTraceCollector,
    ) -> LlmResponse | None:
        """Retries transient LLM gateway failures before giving up."""
        for attempt in range(1, _MAX_LLM_CALL_ATTEMPTS + 1):
            try:
                return await self._llm.complete(
                    messages,
                    tools=tools,
                    use_web_search=use_web_search,
                    use_knowledge=use_knowledge,
                )
            except LlmClientError as exc:
                logger.warning(
                    "LLM request attempt {}/{} failed: {}",
                    attempt,
                    _MAX_LLM_CALL_ATTEMPTS,
                    exc,
                )
                if attempt < _MAX_LLM_CALL_ATTEMPTS:
                    await trace.emit(
                        l10n.sunshine.progress_llm_retry.format(
                            attempt=attempt,
                            max_attempts=_MAX_LLM_CALL_ATTEMPTS,
                        )
                    )
                    await asyncio.sleep(_RETRY_BACKOFF_BASE_SEC * attempt)
                else:
                    await trace.emit(l10n.sunshine.progress_llm_failed)
        return None

    async def _load_agent_prompt(self) -> str:
        """Loads the single external agent system prompt, failing fast if missing."""
        if self._space is None:
            msg = "NicknameSpace is not loaded; cannot run digest agent"
            raise DigestGenerationError(msg)
        return await self._prompts.read(_AGENT_PROMPT_NAME)

    def _execute_nickname_candidates(
        self,
        *,
        base_state: SamplerState,
        sampler_cfg: SamplerConfig,
        session_excluded: set[int],
        offered_sources: dict[str, str],
        offered_batches: list[list[str]],
        candidate_calls: int,
        trace: DigestTraceCollector,
    ) -> tuple[dict[str, JsonValue] | None, int]:
        """Samples a blind shortlist batch and records full candidate provenance in trace."""
        if candidate_calls >= _MAX_RESAMPLE_CALLS:
            return (
                {
                    "error": (
                        "Достигнут лимит перегенераций списка. Выбери одно слово "
                        "из уже показанных кандидатов и вызови submit_digest."
                    )
                },
                candidate_calls,
            )
        if self._space is None:
            return None, candidate_calls
        step_state = SamplerState(
            shown_indices=base_state.shown_indices,
            shown_age_days=base_state.shown_age_days,
            likes=base_state.likes,
            dislikes=base_state.dislikes,
            session_excluded=frozenset(session_excluded),
        )
        try:
            shortlist = sample_blind_shortlist(
                self._space,
                step_state,
                sampler_cfg,
                seed=secrets.randbits(63),
            )
        except SamplerError as exc:
            msg = f"Nickname sampler failed: {exc}"
            raise DigestGenerationError(msg) from exc

        next_calls = candidate_calls + 1
        for cand in shortlist.candidates:
            session_excluded.add(cand.index)
        offered_sources.update(shortlist.source_by_word)
        batch_words = list(shortlist.blind_words)
        offered_batches.append(batch_words)
        trace.record_shortlist_batch(
            batch_index=next_calls,
            words=batch_words,
            source_by_word=dict(shortlist.source_by_word),
        )
        blind_json: list[JsonValue] = list(batch_words)
        return (
            {
                "candidates": blind_json,
                "resamples_remaining": _MAX_RESAMPLE_CALLS - next_calls,
            },
            next_calls,
        )

    async def _execute_search_web(
        self,
        arguments: dict[str, JsonValue],
        search_calls_used: int,
    ) -> tuple[dict[str, JsonValue], bool, int]:
        """Executes native SearXNG `search_web` tool call and returns payload, counted flag, count."""
        if self._searxng is None:
            return {"error": "Веб-поиск через SearXNG не настроен."}, False, 0
        if search_calls_used >= _MAX_WEB_SEARCH_CALLS:
            return {"error": "Достигнут лимит поисковых запросов за один запуск."}, False, 0
        raw_query = arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return {"error": "Поле query должно быть непустой строкой."}, False, 0
        try:
            snippets = await self._searxng.search(raw_query.strip())
        except SearxngClientError as exc:
            logger.warning("Native SearXNG search failed: {}", exc)
            return {"error": "Поиск временно недоступен, продолжи без него."}, True, 0
        results: list[JsonValue] = [
            {"title": item.title, "url": item.url, "snippet": item.snippet}
            for item in snippets
        ]
        return {"results": results}, True, len(snippets)

    def _resolve_agent_tools(self, *, use_native_search: bool) -> tuple[ToolSchema, ...]:
        """Selects the active agent toolset (`get_nickname_candidates`, `submit_digest`, optional `search_web`)."""
        return (*_CORE_AGENT_TOOLS, *_SEARCH_WEB_TOOLS) if use_native_search else _CORE_AGENT_TOOLS

    async def _persist_digest_record(
        self,
        *,
        owner_user_id: int,
        generated: _GeneratedDigest,
    ) -> int:
        """Persists shortlist logs and a single shared `DailyDigest` row, returning its ID."""
        async with self._session_factory() as session:
            sunshine_repo = SunshineRepository(session)
            for batch in generated.offered_batches:
                await sunshine_repo.log_shortlist(generated.local_now.date(), list(batch))
            record = await sunshine_repo.create_digest(
                user_id=owner_user_id,
                digest_type=generated.digest_type,
                base_word=generated.base_word,
                display_word=generated.display_word,
                word_source=generated.word_source,
                html_text=generated.html_text,
                weather_json=generated.weather_json,
            )
            await session.commit()
            return record.id

    async def _send_optional_photo(
        self,
        *,
        chat_id: int,
        deliver_photo: DigestPhoto | None,
    ) -> None:
        if deliver_photo is None:
            return
        try:
            await self._screen_manager.send_photo_notice(
                chat_id=chat_id,
                photo=BufferedInputFile(
                    deliver_photo.image_bytes,
                    filename=deliver_photo.filename,
                ),
                caption=deliver_photo.caption if deliver_photo.caption else None,
            )
        except TelegramAPIError as exc:
            logger.warning("Immich photo notice skipped for telegram_id={}: {}", chat_id, exc)

    async def _deliver_prod_to_recipient(
        self,
        *,
        recipient: _DigestRecipient,
        digest_id: int,
        generated: _GeneratedDigest,
    ) -> None:
        """Pushes a persisted digest to one active user and records its delivery row."""
        l10n = self._screen_manager.lexicon_for(recipient.lang)
        reply_markup = digest_reaction_kb(l10n, digest_id=digest_id, is_admin=recipient.is_admin)
        await self._send_optional_photo(
            chat_id=recipient.telegram_id,
            deliver_photo=generated.deliver_photo,
        )
        sent_msg = await self._screen_manager.push_screen(
            chat_id=recipient.telegram_id,
            text=generated.html_text,
            reply_markup=reply_markup,
            preserve_content=True,
        )
        if sent_msg is not None:
            async with self._session_factory() as session:
                await SunshineRepository(session).record_delivery(
                    digest_id=digest_id,
                    chat_id=recipient.telegram_id,
                    message_id=sent_msg.message_id,
                    is_admin=recipient.is_admin,
                    lang=recipient.lang,
                )
                await session.commit()
        logger.info(
            "Delivered {} digest id={} to telegram_id={} word={} ({})",
            generated.digest_type.value,
            digest_id,
            recipient.telegram_id,
            generated.base_word,
            generated.word_source,
        )

    async def _send_admin_trace(
        self,
        *,
        recipient: _DigestRecipient,
        generated: _GeneratedDigest,
    ) -> None:
        """Sends the detailed agent-step + full-shortlist debug report strictly to an admin chat."""
        l10n = self._screen_manager.lexicon_for(recipient.lang)
        trace_html = format_admin_trace_html(
            l10n=l10n,
            digest_type=generated.digest_type,
            is_test=False,
            base_word=generated.base_word,
            display_word=generated.display_word,
            word_source=generated.word_source,
            trace=generated.trace,
            slot_time_label=generated.local_now.strftime("%H:%M"),
        )
        try:
            await self._screen_manager.send_notice(
                chat_id=recipient.telegram_id,
                text=trace_html,
            )
        except TelegramAPIError as exc:
            logger.warning("Admin trace notice skipped for telegram_id={}: {}", recipient.telegram_id, exc)

    async def _run_agent_loop(
        self,
        *,
        local_now: datetime,
        digest_type: DigestType,
        weather_ctx: UnifiedWeatherContext,
        notes: list[ContextNote],
        recent_digests: list[DailyDigest],
        base_state: SamplerState,
        l10n: LexiconSchema,
        trace: DigestTraceCollector,
        modifier_bundle: ModifierBundle | None = None,
    ) -> tuple[_SubmittedDigest | None, list[list[str]], dict[str, str]]:
        """Executes the single-pass KV-cache-friendly agent loop ending with `submit_digest`."""
        agent_prompt = await self._load_agent_prompt()
        factual_context = _format_factual_context(
            local_now=local_now,
            digest_type=digest_type,
            weather_ctx=weather_ctx,
            notes=notes,
            recent_digests=recent_digests,
            modifier_bundle=modifier_bundle,
        )
        user_prompt = _format_agent_user_prompt(
            factual_context=factual_context,
            web_search_enabled=self._settings.llm.enable_web_search,
        )

        sampler_cfg = make_sampler_config(
            taste_count=self._settings.digest.taste_count,
            explore_count=self._settings.digest.explore_count,
        )
        photo_bytes = _extract_photo_bytes(modifier_bundle)
        messages: list[ChatMessage] = [
            {"role": "system", "content": agent_prompt},
            make_user_message(user_prompt, image_bytes=photo_bytes),
        ]

        use_native_search = self._searxng is not None and self._settings.llm.enable_web_search
        agent_tools = self._resolve_agent_tools(use_native_search=use_native_search)
        session_excluded: set[int] = set(base_state.session_excluded)
        offered_sources: dict[str, str] = {}
        offered_batches: list[list[str]] = []
        candidate_calls = 0
        search_calls = 0

        for step in range(1, self._settings.llm.max_tool_steps + 1):
            await trace.emit(l10n.sunshine.progress_agent_step.format(step=step))
            use_web = (
                step == 1
                and self._settings.llm.enable_web_search
                and not use_native_search
            )
            use_kb = step == 1 and bool(self._settings.llm.knowledge_collection_id.strip())
            response = await self._complete_with_retry(
                messages,
                tools=agent_tools,
                use_web_search=use_web,
                use_knowledge=use_kb,
                l10n=l10n,
                trace=trace,
            )
            if response is None:
                logger.warning("Digest agent step {} failed after retries", step)
                return None, offered_batches, offered_sources

            messages.append(response.to_assistant_message())
            if not response.tool_calls:
                logger.warning("Digest agent step {} returned no tool calls; nudging", step)
                await trace.emit(l10n.sunshine.progress_agent_nudge)
                messages.append({"role": "user", "content": _MISSING_TOOL_NUDGE})
                continue

            for call in response.tool_calls:
                if call.name == "get_nickname_candidates":
                    nick_payload, candidate_calls = self._execute_nickname_candidates(
                        base_state=base_state,
                        sampler_cfg=sampler_cfg,
                        session_excluded=session_excluded,
                        offered_sources=offered_sources,
                        offered_batches=offered_batches,
                        candidate_calls=candidate_calls,
                        trace=trace,
                    )
                    if nick_payload is None:
                        return None, offered_batches, offered_sources
                    await trace.emit(
                        l10n.sunshine.progress_agent_nicknames.format(batch=candidate_calls)
                    )
                    messages.append(make_tool_result_message(call.call_id, nick_payload))
                    continue

                if call.name == "search_web":
                    query_preview = _format_search_query_preview(call.arguments)
                    search_payload, counted, hit_count = await self._execute_search_web(
                        call.arguments,
                        search_calls,
                    )
                    if counted:
                        search_calls += 1
                    await trace.emit(
                        l10n.sunshine.progress_agent_search_done.format(
                            query=query_preview,
                            hits=hit_count,
                        )
                    )
                    messages.append(make_tool_result_message(call.call_id, search_payload))
                    continue

                if call.name == "submit_digest":
                    submitted, submit_err = _validate_submitted_digest(call.arguments, offered_sources)
                    if submitted is None:
                        await trace.emit(
                            l10n.sunshine.progress_agent_fix_detail.format(
                                reason=submit_err if submit_err is not None else "ошибка контракта",
                            )
                        )
                        messages.append(
                            make_tool_result_message(
                                call.call_id,
                                {"error": submit_err if submit_err is not None else "Invalid digest"},
                            )
                        )
                        continue
                    await trace.emit(
                        l10n.sunshine.progress_digest_ready.format(word=submitted.display_word)
                    )
                    return submitted, offered_batches, offered_sources

                messages.append(
                    make_tool_result_message(
                        call.call_id,
                        {"error": f"Unknown tool: {call.name}"},
                    )
                )

        logger.warning(
            "Digest agent exceeded max_tool_steps={} without submit_digest",
            self._settings.llm.max_tool_steps,
        )
        return None, offered_batches, offered_sources

    async def _generate_digest_content(
        self,
        *,
        lang: str,
        digest_type: DigestType,
        use_slot_time: bool,
        on_progress: ProgressCallback | None = None,
    ) -> _GeneratedDigest:
        """Generates one complete digest payload with modifier-first unified city telemetry."""
        now_utc = datetime.now(tz=UTC)
        local_now = self.resolve_reference_time(
            digest_type=digest_type,
            now_utc=now_utc,
            use_slot_time=use_slot_time,
        )
        local_today = local_now.date()
        l10n = self._screen_manager.lexicon_for(lang)
        trace = DigestTraceCollector(l10n=l10n, on_progress=on_progress)

        async with self._session_factory() as session:
            sunshine_repo = SunshineRepository(session)
            places = await sunshine_repo.list_places()
            notes = await sunshine_repo.list_relevant_notes(ref_date=local_today, horizon_days=2)
            recent_digests = await sunshine_repo.list_recent_digests(
                limit=self._settings.digest.history_context_days,
            )
            since_180 = now_utc - timedelta(days=_SAMPLER_HISTORY_DAYS)
            sampler_digests = await sunshine_repo.list_digests_since(since_180)
            cooldown_words = await sunshine_repo.get_recent_shortlist_words(
                ref_date=local_today,
                cooldown_days=_SHORTLIST_COOLDOWN_DAYS,
            )
            await session.commit()

        # Step 1: Select & prepare modifiers FIRST so we know the full unified city list.
        modifier_bundle: ModifierBundle | None = None
        exclude_kinds = (
            _extract_same_day_morning_modifiers(
                recent_digests,
                local_today=local_today,
                settings=self._settings,
            )
            if digest_type is DigestType.EVENING
            else frozenset()
        )
        if self._modifiers is not None:
            await trace.emit(l10n.sunshine.progress_modifiers_loading)
            modifier_bundle = await self._modifiers.prefetch_bundle(
                target_date=local_today,
                recent_weather_json=[item.weather_json for item in recent_digests],
                exclude_kinds=exclude_kinds,
            )
            await trace.emit(
                l10n.sunshine.progress_modifiers_ready.format(
                    summary=modifier_bundle.describe_for_progress()
                )
            )

        # Step 2: Assemble unified city list (saved + world_city + immich) and fetch equal telemetry.
        extra_cities = modifier_bundle.extra_cities if modifier_bundle is not None else ()
        city_targets = build_unified_city_targets(places, extra_cities)
        city_names = ", ".join(target.label for target in city_targets)
        await trace.emit(
            l10n.sunshine.progress_weather_cities.format(
                count=len(city_targets),
                cities=city_names,
            )
        )
        weather_ctx = await collect_unified_weather_context(
            targets=city_targets,
            digest_type=digest_type,
            local_today=local_today,
            weather_client=self._weather,
            geo_client=self._geo,
            climate_client=self._climate,
        )
        norm_ok, norm_total, norm_detail = weather_ctx.describe_for_trace()
        await trace.emit(
            l10n.sunshine.progress_weather_ready.format(
                ok=norm_ok,
                total=norm_total,
                detail=norm_detail,
            )
        )

        base_state = (
            build_sampler_state(
                digests=sampler_digests,
                recent_shortlist_words=cooldown_words,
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

        submitted: _SubmittedDigest | None = None
        offered_batches: list[list[str]] = []
        for run_idx in range(1, _MAX_AGENT_RUN_ATTEMPTS + 1):
            submitted, run_batches, _run_sources = await self._run_agent_loop(
                local_now=local_now,
                digest_type=digest_type,
                weather_ctx=weather_ctx,
                notes=notes,
                recent_digests=recent_digests,
                base_state=base_state,
                l10n=l10n,
                trace=trace,
                modifier_bundle=modifier_bundle,
            )
            offered_batches.extend(run_batches)
            if submitted is not None:
                break
            if run_idx < _MAX_AGENT_RUN_ATTEMPTS:
                logger.warning(
                    "Digest generation run {}/{} failed; retrying full pass",
                    run_idx,
                    _MAX_AGENT_RUN_ATTEMPTS,
                )
                await trace.emit(
                    l10n.sunshine.progress_pass_retry.format(
                        run=run_idx,
                        max_runs=_MAX_AGENT_RUN_ATTEMPTS,
                    )
                )
                await asyncio.sleep(_RETRY_BACKOFF_BASE_SEC * run_idx)

        if submitted is None:
            msg = f"Digest agent failed to submit a valid digest after {_MAX_AGENT_RUN_ATTEMPTS} attempts"
            raise DigestGenerationError(msg)

        deliver_photo = modifier_bundle.photo if modifier_bundle is not None else None
        city_summaries: list[JsonValue] = [
            {"city": city.target.label, "role": city.target.role, "summary": city.weather_line}
            for city in weather_ctx.all_cities
        ]
        mod_values: list[JsonValue] = (
            list(modifier_bundle.active_kind_values) if modifier_bundle is not None else []
        )
        weather_payload: dict[str, JsonValue] = {
            "digest_type": digest_type.value,
            "cities": city_summaries,
            "modifiers": mod_values,
        }
        if deliver_photo is not None:
            weather_payload["immich_asset_id"] = deliver_photo.asset_id

        return _GeneratedDigest(
            local_now=local_now,
            digest_type=digest_type,
            base_word=submitted.base_word,
            display_word=submitted.display_word,
            word_source=submitted.word_source,
            html_text=submitted.html_text,
            offered_batches=tuple(tuple(batch) for batch in offered_batches),
            weather_json=json.dumps(weather_payload, ensure_ascii=False),
            deliver_photo=deliver_photo,
            trace=trace.snapshot(),
        )

    async def generate_test_digest(
        self,
        telegram_id: int,
        *,
        digest_type: DigestType = DigestType.MORNING,
        on_progress: ProgressCallback | None = None,
    ) -> DigestDeliveryResult:
        """Pure dry-run test digest: sends ONLY to admin, writes NOTHING to PostgreSQL."""
        async with self._session_factory() as session:
            user = await UserRepository(session).get_by_telegram_id(telegram_id)
            if user is None:
                msg = f"Target user telegram_id={telegram_id} is not registered in DB"
                raise ValueError(msg)
            lang = user.lang

        generated = await self._generate_digest_content(
            lang=lang,
            digest_type=digest_type,
            use_slot_time=True,
            on_progress=on_progress,
        )
        l10n = self._screen_manager.lexicon_for(lang)
        await self._send_optional_photo(
            chat_id=telegram_id,
            deliver_photo=generated.deliver_photo,
        )
        await self._screen_manager.push_screen(
            chat_id=telegram_id,
            text=generated.html_text,
            reply_markup=test_digest_kb(l10n),
            preserve_content=True,
        )
        logger.info(
            "Delivered DRY-RUN {} test digest to admin telegram_id={} word={} ({})",
            digest_type.value,
            telegram_id,
            generated.base_word,
            generated.word_source,
        )
        return DigestDeliveryResult(
            digest_id=0,
            digest_type=digest_type,
            base_word=generated.base_word,
            display_word=generated.display_word,
            word_source=generated.word_source,
            html_text=generated.html_text,
            trace=generated.trace,
            slot_time_label=generated.local_now.strftime("%H:%M"),
        )

    async def _resolve_scheduled_recipients(self) -> list[_DigestRecipient]:
        """Resolves all active, authorized, non-banned users for a shared digest broadcast."""
        async with self._session_factory() as session:
            users = await UserRepository(session).list_active_recipients()
            return [
                _DigestRecipient(
                    user_id=user.id,
                    telegram_id=user.telegram_id,
                    lang=user.lang,
                    is_admin=user.is_admin,
                )
                for user in users
            ]

    async def run_scheduled_digest(self, digest_type: DigestType) -> None:
        """APScheduler entrypoint generating ONE digest, broadcasting it, and sending admin trace."""
        recipients = await self._resolve_scheduled_recipients()
        if not recipients:
            logger.warning(
                "Skipping scheduled {} digest: no active authorized recipients",
                digest_type.value,
            )
            return

        try:
            generated = await self._generate_digest_content(
                lang=self._settings.telegram.default_language,
                digest_type=digest_type,
                use_slot_time=False,
            )
            digest_id = await self._persist_digest_record(
                owner_user_id=recipients[0].user_id,
                generated=generated,
            )
        except (BotCoreError, SQLAlchemyError):
            logger.exception("Scheduled {} digest generation or persistence failed", digest_type.value)
            return
        except (ValueError, OSError):
            logger.exception("Scheduled {} digest runtime preparation failed", digest_type.value)
            return

        for recipient in recipients:
            try:
                await self._deliver_prod_to_recipient(
                    recipient=recipient,
                    digest_id=digest_id,
                    generated=generated,
                )
                if recipient.is_admin:
                    await self._send_admin_trace(recipient=recipient, generated=generated)
            except (BotCoreError, TelegramAPIError):
                logger.exception(
                    "Scheduled {} digest delivery failed for telegram_id={}",
                    digest_type.value,
                    recipient.telegram_id,
                )
            except OSError:
                logger.exception(
                    "Scheduled {} digest I/O delivery failed for telegram_id={}",
                    digest_type.value,
                    recipient.telegram_id,
                )
