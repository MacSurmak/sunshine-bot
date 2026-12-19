"""Two-step Planner-Writer agentic digest service with external Russian prompts, DB places, and geo telemetry.

Responsibility:
    Coordinates:
    1. DB-backed saved places (`SavedPlace` with switchable `is_current=True` focus).
    2. Concurrent live weather fetching, current-location Air Quality (AQI), exact
       astronomical daylight delta vs yesterday, and NOAA planetary Kp-index.
    3. Recent digest history & active `ContextNote` loading (omitted from prompt when empty).
    4. Step 1 (Planner, thinking ON): external `prompts/digest_planner.md`, blind nickname
       sampling (`get_nickname_candidates` up to 3x), country-stratified GeoNames random
       city weather (`get_random_world_city_weather`), and `submit_plan`.
    5. Step 2 (Writer, thinking OFF via `writer_reasoning_effort`): external
       `prompts/digest_writer.md` rendering clean, natural Russian Telegram HTML from the
       validated plan and clean factual context (without planner tool instructions).
    6. Telegram HTML sanitization, persistence of `DailyDigest` & `ShortlistLog`, and
       delivery via `ScreenManager.push_screen`.

Invariants:
    - Zero hardcoded prompts in Python; all system prompts live in `prompts/*.md`.
    - Preserves OpenWebUI preset defaults unless `writer_temperature` is explicitly set.
    - Enables `use_web_search` and `use_knowledge` strictly on step 1 of Planner.
    - Sanitizes Telegram HTML (strips RAG `[15]` citations, code fences, unsupported tags,
      and auto-closes unbalanced inline tags) before persisting or sending.
    - Validates `base_word` strictly against words offered by `get_nickname_candidates`.
    - Falls back cleanly to localized weather digest if Planner, Writer, or `.npz` fails.

Dependencies:
    asyncio, dataclasses, datetime, html, html.parser, json, re, secrets, typing, loguru,
    sqlalchemy, bot_core.config.settings, bot_core.domain.sunshine,
    bot_core.infrastructure.*, bot_core.presentation.*.

Extension Point:
    Add Phase 2 Immich photo memory or cartographic map attachments directly in
    `generate_and_send_digest`.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
import secrets
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from typing import Final

from aiogram.exceptions import TelegramAPIError
from aiogram.types import BufferedInputFile
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.application.modifier_orchestrator import (
    MONTHS_GENITIVE_RU,
    WEEKDAYS_RU,
    DigestPhoto,
    ModifierBundle,
    ModifierOrchestrator,
)
from bot_core.config.settings import Settings
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.sunshine import (
    ContextNote,
    DailyDigest,
    DigestReaction,
    DigestType,
    SavedPlace,
)
from bot_core.infrastructure.clients.geo import (
    ClimateZone,
    GeoTelemetryClient,
    WorldCityCatalog,
    classify_climate_zone,
    compute_daylight_delta_minutes,
    describe_kp_index,
)
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    JsonValue,
    LlmClientError,
    LlmResponse,
    OpenWebUiClient,
    ToolSchema,
    make_tool_result_message,
    make_user_message,
)
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherSnapshot,
)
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
from bot_core.infrastructure.prompts.loader import PromptLoader, PromptLoadError
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.keyboards.common_kb import main_menu_kb
from bot_core.presentation.keyboards.sunshine_kb import digest_reaction_kb
from bot_core.presentation.messaging.screen_manager import ScreenManager

_MAX_RESAMPLE_CALLS: Final[int] = 3
_MAX_WEB_SEARCH_CALLS: Final[int] = 2
_MAX_LLM_CALL_ATTEMPTS: Final[int] = 3
_MAX_WRITER_ATTEMPTS: Final[int] = 3
_MAX_PLANNER_RUN_ATTEMPTS: Final[int] = 2
_RETRY_BACKOFF_BASE_SEC: Final[float] = 1.5
_MISSING_TOOL_NUDGE: Final[str] = (
    "Не пиши финальный текст на этом шаге: вызови нужный инструмент и заверши план вызовом submit_plan."
)
_SAMPLER_HISTORY_DAYS: Final[int] = 180
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_SECONDS_PER_DAY: Final[float] = 86400.0
_RECENT_ZONES_WINDOW: Final[int] = 2
_RECENT_COUNTRIES_WINDOW: Final[int] = 5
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
_FALLBACK_WORD: Final[str] = "fallback"
_PLANNER_PROMPT_NAME: Final[str] = "digest_planner"
_WRITER_PROMPT_NAME: Final[str] = "digest_writer"

type ProgressCallback = Callable[[str], Awaitable[None]]

_WEEKDAYS_RU: Final[tuple[str, ...]] = WEEKDAYS_RU
_MONTHS_GENITIVE_RU: Final[tuple[str, ...]] = MONTHS_GENITIVE_RU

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

_SEARCH_QUERY_PREVIEW_CHARS: Final[int] = 45

_CORE_PLANNER_TOOLS: Final[tuple[ToolSchema, ...]] = (
    {
        "type": "function",
        "function": {
            "name": "get_nickname_candidates",
            "description": (
                "Возвращает 30 русских существительных-кандидатов для утреннего прозвища. "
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
            "name": "submit_plan",
            "description": (
                "Фиксирует выбранное прозвище и короткий структурированный план (4-5 тезисов) "
                "для финального писателя дайджеста."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_word": {
                        "type": "string",
                        "description": (
                            "Точное исходное слово из get_nickname_candidates без изменений."
                        ),
                    },
                    "display_word": {
                        "type": "string",
                        "description": (
                            "Форма прозвища для обращения (естественно адаптированная по-русски)."
                        ),
                    },
                    "talking_points": {
                        "type": "string",
                        "description": (
                            "Короткий структурированный план на русском (4-5 тезисов: погода/одежда, "
                            "контраст, предзагруженные модификаторы, интонация) без готового художественного текста."
                        ),
                    },
                },
                "required": ["base_word", "display_word", "talking_points"],
                "additionalProperties": False,
            },
        },
    },
)

_WORLD_CITY_TOOLS: Final[tuple[ToolSchema, ...]] = (
    {
        "type": "function",
        "function": {
            "name": "get_random_world_city_weather",
            "description": (
                "Выбирает случайный населённый пункт Земли из полной базы GeoNames (237k+ точек "
                "в 246 странах), возвращает его координаты, высоту, население и живую погоду сейчас."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
)

_PLANNER_TOOLS: Final[tuple[ToolSchema, ...]] = (
    _CORE_PLANNER_TOOLS[0],
    *_WORLD_CITY_TOOLS,
    _CORE_PLANNER_TOOLS[1],
)

_SEARCH_WEB_TOOLS: Final[tuple[ToolSchema, ...]] = (
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Выполняет быстрый веб-поиск через локальный SearXNG и возвращает короткие "
                "сниппеты (заголовок, ссылка, фрагмент). Используй, чтобы самостоятельно найти "
                "или перепроверить интересный факт о выбранной точке мира, историческом событии "
                "или научной новости."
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


@dataclass(frozen=True)
class DigestDeliveryResult:
    """Structured outcome of generating, persisting, and sending a digest."""

    digest_id: int
    base_word: str
    display_word: str
    word_source: str
    html_text: str
    used_fallback: bool


@dataclass(frozen=True)
class _DigestPlan:
    """Validated plan returned by Step 1 (Planner, thinking ON) via `submit_plan`."""

    base_word: str
    display_word: str
    word_source: str
    talking_points: str


@dataclass(frozen=True)
class _SubmittedDigest:
    """Final digest produced by Step 2 (Writer, thinking OFF)."""

    base_word: str
    display_word: str
    word_source: str
    html_text: str


@dataclass(frozen=True)
class _WeatherContext:
    """Bundled live weather and geophysical signals for digest prompt construction."""

    current_snapshot: WeatherSnapshot | None
    contrast_snapshots: tuple[WeatherSnapshot, ...]
    all_snapshots: tuple[WeatherSnapshot, ...]
    aqi_label: str | None
    daylight_delta_min: int | None
    kp_index: float | None


@dataclass(frozen=True)
class _DigestRecipient:
    """Detached snapshot of an active user receiving a generated digest."""

    user_id: int
    telegram_id: int
    lang: str
    is_admin: bool


@dataclass(frozen=True)
class _GeneratedDigest:
    """Generated digest content ready for DB persistence and delivery to one or more users."""

    local_now: datetime
    base_word: str
    display_word: str
    word_source: str
    html_text: str
    used_fallback: bool
    offered_batches: tuple[tuple[str, ...], ...]
    weather_json: str
    deliver_photo: DigestPhoto | None


class _TelegramHtmlSanitizer(HTMLParser):
    """Sanitizes LLM output to strictly balanced Telegram-supported inline HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._open_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lower = tag.lower()
        if lower in _ALLOWED_TG_TAGS:
            self._open_tags.append(lower)
            self._parts.append(f"<{lower}>")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower not in _ALLOWED_TG_TAGS or lower not in self._open_tags:
            return
        while self._open_tags:
            top = self._open_tags.pop()
            self._parts.append(f"</{top}>")
            if top == lower:
                break

    def handle_data(self, data: str) -> None:
        self._parts.append(html.escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._parts.append(f"&#{name};")

    def finalize(self) -> str:
        """Closes any unclosed allowed tags and returns sanitized Telegram HTML."""
        while self._open_tags:
            self._parts.append(f"</{self._open_tags.pop()}>")
        return "".join(self._parts)


def strip_rag_citations(text: str) -> str:
    """Removes inline OpenWebUI RAG citation markers like `[15]` from Telegram HTML."""
    cleaned = _RAG_CITATION_RE.sub("", text)
    return cleaned.strip()


def sanitize_telegram_html(text: str) -> str:
    """Normalizes LLM digest output into safe, balanced Telegram HTML."""
    cleaned = strip_rag_citations(text)
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    cleaned = _BR_TAG_RE.sub("\n", cleaned)
    cleaned = _P_CLOSE_RE.sub("\n\n", cleaned)
    cleaned = _P_OPEN_RE.sub("", cleaned)
    cleaned = _MD_BOLD_RE.sub(r"<b>\1</b>", cleaned)

    sanitizer = _TelegramHtmlSanitizer()
    sanitizer.feed(cleaned)
    sanitizer.close()
    result = sanitizer.finalize()
    result = _MULTI_NEWLINE_RE.sub("\n\n", result)
    return result.strip()


def build_sampler_state(
    *,
    digests: list[DailyDigest],
    recent_shortlist_words: set[str],
    space: NicknameSpace,
    now_utc: datetime,
) -> SamplerState:
    """Converts 180-day DB digest history and 3-day shortlist logs into a `SamplerState`."""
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
        age_days = max(0.0, (now_utc - created).total_seconds() / _SECONDS_PER_DAY)
        shown_indices.append(idx)
        shown_ages.append(age_days)

        if digest.reaction == DigestReaction.HEART.value:
            weight = digest.reaction_weight if digest.reaction_weight > 0.0 else HEART_WEIGHT
            likes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))
        elif digest.reaction == DigestReaction.LAUGH.value:
            weight = digest.reaction_weight if digest.reaction_weight > 0.0 else LAUGH_WEIGHT
            likes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))
        elif digest.reaction == DigestReaction.DISLIKE.value:
            weight = digest.reaction_weight if digest.reaction_weight > 0.0 else DISLIKE_WEIGHT
            dislikes.append(ReactionRecord(word_index=idx, weight=weight, age_days=age_days))

    excluded: set[int] = set()
    for word in recent_shortlist_words:
        word_idx = space.word_to_index.get(word)
        if word_idx is not None:
            excluded.add(word_idx)

    return SamplerState(
        shown_indices=tuple(shown_indices),
        shown_age_days=tuple(shown_ages),
        likes=tuple(likes),
        dislikes=tuple(dislikes),
        session_excluded=frozenset(excluded),
    )


def _extract_photo_bytes(modifier_bundle: ModifierBundle | None) -> bytes | None:
    """Returns attached Immich preview bytes when a photo modifier is active."""
    if modifier_bundle is None or modifier_bundle.photo is None:
        return None
    return modifier_bundle.photo.image_bytes


def _format_search_query_preview(arguments: dict[str, JsonValue]) -> str:
    """Formats a truncated search query preview for live progress messages."""
    raw_q = arguments.get("query")
    if isinstance(raw_q, str) and raw_q.strip():
        return raw_q.strip()[:_SEARCH_QUERY_PREVIEW_CHARS]
    return "…"


def _format_daylight_delta_ru(delta_min: int) -> str:
    if delta_min > 0:
        return f"+{delta_min} мин к вчерашнему дню"
    if delta_min < 0:
        return f"{delta_min} мин к вчерашнему дню"
    return "без изменений к вчерашнему дню (около солнцестояния)"


def _format_weather_lines(weather_ctx: _WeatherContext) -> list[str]:
    """Formats current location weather, contrast cities, and geomagnetic telemetry."""
    lines: list[str] = []
    if weather_ctx.current_snapshot is not None:
        current_line = weather_ctx.current_snapshot.to_prompt_line()
        extras: list[str] = []
        if weather_ctx.daylight_delta_min is not None:
            extras.append(f"динамика света: {_format_daylight_delta_ru(weather_ctx.daylight_delta_min)}")
        if weather_ctx.aqi_label:
            extras.append(f"качество воздуха: {weather_ctx.aqi_label}")
        if extras:
            current_line = f"{current_line}; {'; '.join(extras)}"
        lines.append("Текущее местонахождение (главный фокус сообщения):")
        lines.append(f"- {current_line}")
    else:
        lines.append("Текущее местонахождение: погода временно недоступна.")

    if weather_ctx.contrast_snapshots:
        lines.append("")
        lines.append("Другие сохранённые города (используй для живого контраста):")
        lines.extend(f"- {snap.to_prompt_line()}" for snap in weather_ctx.contrast_snapshots)

    if weather_ctx.kp_index is not None:
        lines.append("")
        lines.append(f"Геомагнитная обстановка: {describe_kp_index(weather_ctx.kp_index)}")
    return lines


def _format_notes_lines(notes: list[ContextNote]) -> list[str]:
    """Formats active context notes; returns empty list when there are no notes."""
    if not notes:
        return []
    lines: list[str] = ["", "Активные заметки и напоминания (обязательно органично вплети):"]
    for note in notes:
        when_parts: list[str] = []
        if note.event_date is not None:
            note_weekday = _WEEKDAYS_RU[note.event_date.weekday()]
            when_parts.append(f"{note.event_date.strftime('%d.%m.%Y')} ({note_weekday})")
        if note.event_time is not None:
            when_parts.append(note.event_time.strftime("%H:%M"))
        when_str = " ".join(when_parts) if when_parts else "актуально сейчас"
        lines.append(f"- [{when_str}] {note.summary}")
    return lines


def _format_recent_digests_lines(recent_digests: list[DailyDigest]) -> list[str]:
    """Formats recent digests and reactions so the planner avoids repetition."""
    if not recent_digests:
        return []
    lines: list[str] = ["", "Недавние дайджесты и реакции (не повторяй заходы и формулировки):"]
    for item in recent_digests:
        snippet = " ".join(item.html_text.split())[:140]
        lines.append(
            f"- слово={item.display_word} ({item.base_word}), "
            f"реакция={item.reaction}: {snippet}"
        )
    return lines


async def _emit_progress(on_progress: ProgressCallback | None, message: str) -> None:
    """Forwards a concise stage update to the optional admin progress callback."""
    if on_progress is not None:
        await on_progress(message)


def _format_factual_context(
    *,
    local_now: datetime,
    weather_ctx: _WeatherContext,
    notes: list[ContextNote],
    recent_digests: list[DailyDigest],
    modifier_bundle: ModifierBundle | None = None,
) -> str:
    """Assembles the clean Russian factual context shared by Planner and Writer."""
    weekday = _WEEKDAYS_RU[local_now.weekday()]
    month_ru = _MONTHS_GENITIVE_RU[local_now.month - 1]
    season_ru = _SEASONS_RU[local_now.month - 1]
    lines: list[str] = [
        (
            f"Текущая дата и время (МСК): {local_now.day} {month_ru} {local_now.year} "
            f"({weekday}, сезон: {season_ru}), {local_now.strftime('%H:%M')}"
        ),
        "",
    ]
    lines.extend(_format_weather_lines(weather_ctx))
    if modifier_bundle is not None:
        lines.extend(modifier_bundle.to_prompt_lines())
    lines.extend(_format_notes_lines(notes))
    lines.extend(_format_recent_digests_lines(recent_digests))
    return "\n".join(lines)


def _format_planner_prompt(
    *,
    factual_context: str,
    web_search_enabled: bool,
    world_city_tool_enabled: bool = True,
) -> str:
    """Wraps factual context with Step 1 (Planner) tool-calling instructions."""
    lines: list[str] = [factual_context]
    if web_search_enabled:
        lines.append("")
        lines.append(
            "Опционально: если для предзагруженного сюжета не хватает факта, "
            "можно сделать один точный запрос через `search_web` без ссылок и сносок в плане."
        )

    lines.append("")
    if world_city_tool_enabled:
        lines.append(
            "Вызови `get_nickname_candidates`, при отсутствии срочных заметок — "
            "`get_random_world_city_weather`, и зафиксируй план через `submit_plan`."
        )
    else:
        lines.append(
            "Вызови `get_nickname_candidates`, используй предзагруженные модификаторы "
            "из сводки и зафиксируй план через `submit_plan`."
        )
    return "\n".join(lines)


def _validate_submitted_plan(
    arguments: dict[str, JsonValue],
    offered_sources: dict[str, str],
) -> tuple[_DigestPlan | None, str | None]:
    """Validates `submit_plan` tool arguments against the blind shortlist."""
    raw_base = arguments.get("base_word")
    raw_display = arguments.get("display_word")
    raw_points = arguments.get("talking_points")
    if (
        not isinstance(raw_base, str)
        or not isinstance(raw_display, str)
        or not isinstance(raw_points, str)
        or not raw_points.strip()
    ):
        return None, "base_word, display_word и talking_points должны быть непустыми строками"

    base_word = raw_base.strip()
    stripped_display = raw_display.strip()
    display_word = stripped_display if stripped_display else base_word
    if base_word not in offered_sources:
        return (
            None,
            f"Слово '{base_word}' отсутствует в списке get_nickname_candidates. "
            "Возьми точное слово из списка.",
        )
    return (
        _DigestPlan(
            base_word=base_word,
            display_word=display_word,
            word_source=offered_sources[base_word],
            talking_points=strip_rag_citations(raw_points),
        ),
        None,
    )


def _pick_random_fallback_word(
    *,
    space: NicknameSpace | None,
    base_state: SamplerState,
    sampler_cfg: SamplerConfig,
    offered_sources: dict[str, str],
) -> tuple[str, str, str]:
    """Selects a random nickname word even when the LLM is completely unavailable."""
    if offered_sources:
        word, source = secrets.choice(list(offered_sources.items()))
        return word, word, source
    if space is None:
        return _FALLBACK_WORD, _FALLBACK_WORD, _FALLBACK_WORD
    try:
        shortlist = sample_blind_shortlist(
            space,
            base_state,
            sampler_cfg,
            seed=secrets.randbits(63),
        )
    except SamplerError as exc:
        logger.warning("Fallback random word sampling failed: {}", exc)
        return _FALLBACK_WORD, _FALLBACK_WORD, _FALLBACK_WORD
    if not shortlist.candidates:
        return _FALLBACK_WORD, _FALLBACK_WORD, _FALLBACK_WORD
    chosen = secrets.choice(list(shortlist.candidates))
    return chosen.word, chosen.word, chosen.source


def _build_fallback_digest(
    *,
    l10n: LexiconSchema,
    weather_snapshots: tuple[WeatherSnapshot, ...],
    notes: list[ContextNote],
    display_word: str | None = None,
) -> str:
    """Builds a clean localized fallback morning digest when the LLM is unavailable."""
    header = l10n.sunshine.digest_fallback_header
    if display_word is not None and display_word != _FALLBACK_WORD:
        header = f"{header} ({html.escape(display_word)})"
    parts: list[str] = [header]
    if weather_snapshots:
        weather_lines = [
            l10n.sunshine.digest_fallback_weather_line.format(
                label=html.escape(snap.label),
                temp=f"{snap.temp_c:+d}",
                feels_like=f"{snap.feels_like_c:+d}",
                description=html.escape(snap.description),
                wind=snap.wind_speed_ms,
            )
            for snap in weather_snapshots
        ]
        parts.append("\n".join(weather_lines))
    if notes:
        note_lines = [f"• {html.escape(note.summary)}" for note in notes]
        parts.append("\n".join(note_lines))
    parts.append(l10n.sunshine.digest_fallback_footer)
    return "\n\n".join(parts)


class DigestService:
    """Generates, refines, persists, and delivers daily digests with blind nickname learning."""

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
        world_cities: WorldCityCatalog | None = None,
        searxng_client: SearxngClient | None = None,
        modifier_orchestrator: ModifierOrchestrator | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._weather = weather_client
        self._llm = llm_client
        self._prompts = prompt_loader
        self._screen_manager = screen_manager
        self._settings = settings
        self._space = nickname_space
        self._geo = geo_client
        self._world_cities = world_cities
        self._searxng = searxng_client
        self._modifiers = modifier_orchestrator
        self._recent_world_zones: deque[ClimateZone] = deque(maxlen=_RECENT_ZONES_WINDOW)
        self._recent_world_countries: deque[str] = deque(maxlen=_RECENT_COUNTRIES_WINDOW)

    async def _fetch_place_weather(self, place: SavedPlace) -> WeatherSnapshot:
        """Fetches weather for a DB-backed `SavedPlace` by coordinates or city query."""
        if place.lat is not None and place.lon is not None:
            return await self._weather.get_by_coords(
                lat=place.lat,
                lon=place.lon,
                label=place.name,
            )
        query = place.query_city if place.query_city else place.name
        return await self._weather.get_by_city(query, label=place.name)

    async def _collect_weather_context(
        self,
        *,
        places: list[SavedPlace],
        local_date: datetime,
    ) -> _WeatherContext:
        """Fetches live weather for all saved places + AQI, Kp-index, and daylight delta."""
        weather_tasks = [self._fetch_place_weather(place) for place in places]
        kp_task = self._geo.get_latest_kp_index() if self._geo is not None else asyncio.sleep(0, result=None)
        raw_results = await asyncio.gather(*weather_tasks, kp_task, return_exceptions=True)

        weather_raw = raw_results[:-1]
        kp_raw = raw_results[-1]
        kp_index = kp_raw if isinstance(kp_raw, float) else None

        current_snap: WeatherSnapshot | None = None
        contrast_snaps: list[WeatherSnapshot] = []
        all_snaps: list[WeatherSnapshot] = []

        for place, item in zip(places, weather_raw, strict=True):
            if isinstance(item, WeatherSnapshot):
                all_snaps.append(item)
                if place.is_current and current_snap is None:
                    current_snap = item
                else:
                    contrast_snaps.append(item)
            elif isinstance(item, WeatherClientError):
                logger.warning("Weather fetch skipped for '{}': {}", place.name, item)
            elif isinstance(item, BaseException):
                logger.warning("Unexpected weather error for '{}': {}", place.name, item)

        if current_snap is None and all_snaps:
            current_snap = all_snaps[0]
            contrast_snaps = all_snaps[1:]

        aqi_label: str | None = None
        daylight_delta_min: int | None = None
        if current_snap is not None and current_snap.lat is not None and current_snap.lon is not None:
            daylight_delta_min = compute_daylight_delta_minutes(
                current_snap.lat,
                local_date.date(),
            )
            aqi_label = await self._weather.get_air_quality(
                lat=current_snap.lat,
                lon=current_snap.lon,
            )

        return _WeatherContext(
            current_snapshot=current_snap,
            contrast_snapshots=tuple(contrast_snaps),
            all_snapshots=tuple(all_snaps),
            aqi_label=aqi_label,
            daylight_delta_min=daylight_delta_min,
            kp_index=kp_index,
        )

    async def _fetch_random_world_city_payload(self) -> tuple[dict[str, JsonValue], str | None]:
        """Picks a country-stratified random GeoNames settlement and fetches live weather."""
        if self._world_cities is None:
            return {
                "error": (
                    "База городов GeoNames не загружена (выполните `make fetch-cities`). "
                    "Пропусти случайный город и переходи к submit_plan."
                )
            }, None

        city = self._world_cities.pick_random_city(
            exclude_zones=frozenset(self._recent_world_zones),
            exclude_countries=frozenset(self._recent_world_countries),
        )
        zone = classify_climate_zone(city)
        self._recent_world_zones.append(zone)
        self._recent_world_countries.append(city.country_code)
        try:
            snap = await self._weather.get_by_coords(
                lat=city.lat,
                lon=city.lon,
                label=city.name,
            )
            weather_line = snap.to_prompt_line()
        except WeatherClientError as exc:
            logger.debug("World city weather unavailable for '{}' ({}): {}", city.name, city.country_code, exc)
            weather_line = "данные погоды временно недоступны"

        payload: dict[str, JsonValue] = {
            "name": city.name,
            "country_code": city.country_code,
            "climate_zone": zone.value,
            "lat": round(city.lat, 2),
            "lon": round(city.lon, 2),
            "population": city.population,
            "weather": weather_line,
        }
        elev_part = ""
        if city.elevation_m is not None:
            payload["elevation_m"] = city.elevation_m
            elev_part = f", высота {city.elevation_m} м"
        fact_line = (
            f"{city.name} ({city.country_code}, {round(city.lat, 2)}°, {round(city.lon, 2)}°, "
            f"население {city.population}{elev_part}): {weather_line}"
        )
        return payload, fact_line

    async def _complete_with_retry(
        self,
        messages: list[ChatMessage],
        *,
        tools: tuple[ToolSchema, ...] | None,
        use_web_search: bool,
        use_knowledge: bool,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        l10n: LexiconSchema | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> LlmResponse | None:
        """Retries transient LLM gateway failures before giving up."""
        for attempt in range(1, _MAX_LLM_CALL_ATTEMPTS + 1):
            try:
                return await self._llm.complete(
                    messages,
                    tools=tools,
                    use_web_search=use_web_search,
                    use_knowledge=use_knowledge,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                )
            except LlmClientError as exc:
                logger.warning(
                    "LLM request attempt {}/{} failed: {}",
                    attempt,
                    _MAX_LLM_CALL_ATTEMPTS,
                    exc,
                )
                if attempt < _MAX_LLM_CALL_ATTEMPTS:
                    if l10n is not None:
                        await _emit_progress(
                            on_progress,
                            l10n.sunshine.progress_llm_retry.format(
                                attempt=attempt,
                                max_attempts=_MAX_LLM_CALL_ATTEMPTS,
                            ),
                        )
                    await asyncio.sleep(_RETRY_BACKOFF_BASE_SEC * attempt)
                elif l10n is not None:
                    await _emit_progress(on_progress, l10n.sunshine.progress_llm_failed)
        return None

    async def _run_writer_pass(
        self,
        *,
        plan: _DigestPlan,
        context_summary: str,
        world_city_fact: str | None,
        l10n: LexiconSchema,
        photo_bytes: bytes | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> str | None:
        """Runs Step 2 (Writer) with thinking disabled and retries empty/transient responses."""
        try:
            writer_prompt = await self._prompts.read(_WRITER_PROMPT_NAME)
        except PromptLoadError as exc:
            logger.error("Writer prompt load failed: {}", exc)
            return None

        writer_parts: list[str] = [
            f"Выбранное прозвище: {plan.display_word} (словарная форма: {plan.base_word})",
            "",
            "Утверждённый план (тезисы):",
            plan.talking_points,
            "",
            "Исходная фактическая сводка (опирайся только на эти цифры):",
            context_summary,
        ]
        if world_city_fact is not None:
            writer_parts.extend(["", f"Случайный населённый пункт мира (GeoNames): {world_city_fact}"])

        messages: list[ChatMessage] = [
            {"role": "system", "content": writer_prompt},
            make_user_message("\n".join(writer_parts), image_bytes=photo_bytes),
        ]
        effort_raw = self._settings.llm.writer_reasoning_effort.strip()
        effort_arg = effort_raw if effort_raw else None
        await _emit_progress(on_progress, l10n.sunshine.progress_writer_start)
        for attempt in range(1, _MAX_WRITER_ATTEMPTS + 1):
            response = await self._complete_with_retry(
                messages,
                tools=None,
                use_web_search=False,
                use_knowledge=False,
                reasoning_effort=effort_arg,
                temperature=self._settings.llm.writer_temperature,
                l10n=l10n,
                on_progress=on_progress,
            )
            if response is None:
                return None
            cleaned = sanitize_telegram_html(response.content)
            if cleaned:
                return cleaned
            logger.warning("Digest writer returned empty text (attempt {}/{})", attempt, _MAX_WRITER_ATTEMPTS)
            if attempt < _MAX_WRITER_ATTEMPTS:
                await _emit_progress(
                    on_progress,
                    l10n.sunshine.progress_writer_empty.format(
                        attempt=attempt,
                        max_attempts=_MAX_WRITER_ATTEMPTS,
                    ),
                )
                await asyncio.sleep(_RETRY_BACKOFF_BASE_SEC * attempt)
        return None

    async def _load_planner_prompt(self) -> str | None:
        """Loads the external planner system prompt, logging cleanly on failure."""
        if self._space is None:
            logger.warning("NicknameSpace is not loaded; falling back to weather-only digest")
            return None
        try:
            return await self._prompts.read(_PLANNER_PROMPT_NAME)
        except PromptLoadError as exc:
            logger.error("Planner prompt load failed: {}", exc)
            return None

    def _execute_nickname_candidates(
        self,
        *,
        base_state: SamplerState,
        sampler_cfg: SamplerConfig,
        session_excluded: set[int],
        offered_sources: dict[str, str],
        offered_batches: list[list[str]],
        candidate_calls: int,
    ) -> tuple[dict[str, JsonValue] | None, int]:
        """Samples a blind shortlist batch and updates session tracking state."""
        if candidate_calls >= _MAX_RESAMPLE_CALLS:
            return (
                {
                    "error": (
                        "Достигнут лимит перегенераций списка. Выбери одно слово "
                        "из уже показанных кандидатов и вызови submit_plan."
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
            logger.warning("Nickname sampler failed: {}", exc)
            return None, candidate_calls

        next_calls = candidate_calls + 1
        for cand in shortlist.candidates:
            session_excluded.add(cand.index)
        offered_sources.update(shortlist.source_by_word)
        batch_words = list(shortlist.blind_words)
        offered_batches.append(batch_words)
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
    ) -> tuple[dict[str, JsonValue], bool]:
        """Executes native SearXNG `search_web` tool call and returns JSON payload + counted flag."""
        if self._searxng is None:
            return {"error": "Веб-поиск через SearXNG не настроен."}, False
        if search_calls_used >= _MAX_WEB_SEARCH_CALLS:
            return {"error": "Достигнут лимит поисковых запросов за один запуск."}, False
        raw_query = arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return {"error": "Поле query должно быть непустой строкой."}, False
        try:
            snippets = await self._searxng.search(raw_query.strip())
        except SearxngClientError as exc:
            logger.warning("Native SearXNG search failed: {}", exc)
            return {"error": "Поиск временно недоступен, продолжи без него."}, True
        results: list[JsonValue] = [
            {"title": item.title, "url": item.url, "snippet": item.snippet}
            for item in snippets
        ]
        return {"results": results}, True

    def _resolve_planner_tools(
        self,
        *,
        world_city_tool_enabled: bool,
        use_native_search: bool,
    ) -> tuple[ToolSchema, ...]:
        """Selects the active planner toolset (omitting duplicate world-city tool when pre-fetched)."""
        base_tools = _PLANNER_TOOLS if world_city_tool_enabled else _CORE_PLANNER_TOOLS
        return (*base_tools, *_SEARCH_WEB_TOOLS) if use_native_search else base_tools

    async def _persist_digest_record(
        self,
        *,
        owner_user_id: int,
        generated: _GeneratedDigest,
        digest_type: DigestType,
    ) -> int:
        """Persists shortlist logs and a single shared `DailyDigest` row, returning its ID."""
        async with self._session_factory() as session:
            sunshine_repo = SunshineRepository(session)
            for batch in generated.offered_batches:
                await sunshine_repo.log_shortlist(generated.local_now.date(), list(batch))
            record = await sunshine_repo.create_digest(
                user_id=owner_user_id,
                digest_type=digest_type,
                base_word=generated.base_word,
                display_word=generated.display_word,
                word_source=generated.word_source,
                html_text=generated.html_text,
                weather_json=generated.weather_json,
            )
            await session.commit()
            return record.id

    async def _deliver_to_recipient(
        self,
        *,
        recipient: _DigestRecipient,
        digest_id: int,
        generated: _GeneratedDigest,
        digest_type: DigestType,
    ) -> DigestDeliveryResult:
        """Pushes the optional photo notice and digest screen to one recipient."""
        l10n = self._screen_manager.lexicon_for(recipient.lang)
        reply_markup = (
            main_menu_kb(l10n, is_admin=recipient.is_admin)
            if generated.used_fallback
            else digest_reaction_kb(l10n, digest_id=digest_id, is_admin=recipient.is_admin)
        )
        deliver_photo = generated.deliver_photo
        if deliver_photo is not None:
            try:
                await self._screen_manager.send_photo_notice(
                    chat_id=recipient.telegram_id,
                    photo=BufferedInputFile(
                        deliver_photo.image_bytes,
                        filename=deliver_photo.filename,
                    ),
                    caption=deliver_photo.caption if deliver_photo.caption else None,
                )
            except TelegramAPIError as exc:
                logger.warning(
                    "Immich photo notice skipped for telegram_id={}: {}",
                    recipient.telegram_id,
                    exc,
                )
        await self._screen_manager.push_screen(
            chat_id=recipient.telegram_id,
            text=generated.html_text,
            reply_markup=reply_markup,
            preserve_content=True,
        )
        logger.info(
            "Delivered {} digest id={} to telegram_id={} word={} ({}) fallback={}",
            digest_type.value,
            digest_id,
            recipient.telegram_id,
            generated.base_word,
            generated.word_source,
            generated.used_fallback,
        )
        return DigestDeliveryResult(
            digest_id=digest_id,
            base_word=generated.base_word,
            display_word=generated.display_word,
            word_source=generated.word_source,
            html_text=generated.html_text,
            used_fallback=generated.used_fallback,
        )

    async def _run_agent_loop(
        self,
        *,
        local_now: datetime,
        weather_ctx: _WeatherContext,
        notes: list[ContextNote],
        recent_digests: list[DailyDigest],
        base_state: SamplerState,
        l10n: LexiconSchema,
        modifier_bundle: ModifierBundle | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[_SubmittedDigest | None, list[list[str]], dict[str, str]]:
        """Executes Step 1 (Planner) followed by Step 2 (Writer) over pre-fetched context."""
        planner_prompt = await self._load_planner_prompt()
        if self._space is None or planner_prompt is None:
            return None, [], {}

        world_city_tool_enabled = self._modifiers is None
        factual_context = _format_factual_context(
            local_now=local_now,
            weather_ctx=weather_ctx,
            notes=notes,
            recent_digests=recent_digests,
            modifier_bundle=modifier_bundle,
        )
        user_prompt = _format_planner_prompt(
            factual_context=factual_context,
            web_search_enabled=self._settings.llm.enable_web_search,
            world_city_tool_enabled=world_city_tool_enabled,
        )

        sampler_cfg = make_sampler_config(
            taste_count=self._settings.digest.taste_count,
            explore_count=self._settings.digest.explore_count,
        )
        photo_bytes = _extract_photo_bytes(modifier_bundle)
        messages: list[ChatMessage] = [
            {"role": "system", "content": planner_prompt},
            make_user_message(user_prompt, image_bytes=photo_bytes),
        ]

        use_native_search = self._searxng is not None and self._settings.llm.enable_web_search
        planner_tools = self._resolve_planner_tools(
            world_city_tool_enabled=world_city_tool_enabled,
            use_native_search=use_native_search,
        )
        session_excluded: set[int] = set(base_state.session_excluded)
        offered_sources: dict[str, str] = {}
        offered_batches: list[list[str]] = []
        candidate_calls = 0
        search_calls = 0
        world_city_fact: str | None = None

        for step in range(1, self._settings.llm.max_tool_steps + 1):
            await _emit_progress(
                on_progress,
                l10n.sunshine.progress_planner_step.format(step=step),
            )
            use_web = (
                step == 1
                and self._settings.llm.enable_web_search
                and not use_native_search
            )
            use_kb = step == 1 and bool(self._settings.llm.knowledge_collection_id.strip())
            response = await self._complete_with_retry(
                messages,
                tools=planner_tools,
                use_web_search=use_web,
                use_knowledge=use_kb,
                l10n=l10n,
                on_progress=on_progress,
            )
            if response is None:
                logger.warning("Digest planner step {} failed after retries", step)
                return None, offered_batches, offered_sources

            messages.append(response.to_assistant_message())
            if not response.tool_calls:
                logger.warning(
                    "Digest planner step {} returned no tool calls; nudging to continue",
                    step,
                )
                await _emit_progress(on_progress, l10n.sunshine.progress_planner_nudge)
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
                    )
                    if nick_payload is None:
                        return None, offered_batches, offered_sources
                    await _emit_progress(
                        on_progress,
                        l10n.sunshine.progress_planner_nicknames.format(batch=candidate_calls),
                    )
                    messages.append(make_tool_result_message(call.call_id, nick_payload))
                    continue

                if call.name == "get_random_world_city_weather":
                    city_payload, city_fact = await self._fetch_random_world_city_payload()
                    if city_fact is not None:
                        world_city_fact = city_fact
                    messages.append(make_tool_result_message(call.call_id, city_payload))
                    continue

                if call.name == "search_web":
                    await _emit_progress(
                        on_progress,
                        l10n.sunshine.progress_planner_search.format(
                            query=_format_search_query_preview(call.arguments)
                        ),
                    )
                    search_payload, counted = await self._execute_search_web(
                        call.arguments,
                        search_calls,
                    )
                    if counted:
                        search_calls += 1
                    messages.append(make_tool_result_message(call.call_id, search_payload))
                    continue

                if call.name == "submit_plan":
                    plan, plan_err = _validate_submitted_plan(call.arguments, offered_sources)
                    if plan is None:
                        await _emit_progress(on_progress, l10n.sunshine.progress_planner_word_fix)
                        messages.append(
                            make_tool_result_message(call.call_id, {"error": plan_err if plan_err is not None else "Invalid plan"})
                        )
                        continue
                    await _emit_progress(
                        on_progress,
                        l10n.sunshine.progress_plan_ready.format(word=plan.display_word),
                    )
                    final_html = await self._run_writer_pass(
                        plan=plan,
                        context_summary=factual_context,
                        world_city_fact=world_city_fact,
                        l10n=l10n,
                        photo_bytes=photo_bytes,
                        on_progress=on_progress,
                    )
                    submitted = (
                        _SubmittedDigest(
                            base_word=plan.base_word,
                            display_word=plan.display_word,
                            word_source=plan.word_source,
                            html_text=final_html,
                        )
                        if final_html is not None
                        else None
                    )
                    return submitted, offered_batches, offered_sources

                messages.append(
                    make_tool_result_message(
                        call.call_id,
                        {"error": f"Unknown tool: {call.name}"},
                    )
                )

        logger.warning(
            "Digest planner exceeded max_tool_steps={} without submit_plan",
            self._settings.llm.max_tool_steps,
        )
        return None, offered_batches, offered_sources

    async def _generate_digest_content(
        self,
        *,
        lang: str,
        on_progress: ProgressCallback | None = None,
    ) -> _GeneratedDigest:
        """Generates one complete digest payload using shared digest history and sampler state."""
        now_utc = datetime.now(tz=UTC)
        local_now = now_utc.astimezone(self._settings.tz)
        local_today = local_now.date()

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

        l10n = self._screen_manager.lexicon_for(lang)
        await _emit_progress(
            on_progress,
            l10n.sunshine.progress_weather.format(count=len(places)),
        )
        weather_ctx = await self._collect_weather_context(places=places, local_date=local_now)
        modifier_bundle: ModifierBundle | None = None
        if self._modifiers is not None:
            await _emit_progress(on_progress, l10n.sunshine.progress_modifiers_loading)
            modifier_bundle = await self._modifiers.prefetch_bundle(
                current_snap=weather_ctx.current_snapshot,
                target_date=local_today,
                recent_weather_json=[item.weather_json for item in recent_digests],
            )
            await _emit_progress(
                on_progress,
                l10n.sunshine.progress_modifiers_ready.format(
                    summary=modifier_bundle.describe_for_progress()
                ),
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
        offered_sources: dict[str, str] = {}
        for run_idx in range(1, _MAX_PLANNER_RUN_ATTEMPTS + 1):
            submitted, run_batches, run_sources = await self._run_agent_loop(
                local_now=local_now,
                weather_ctx=weather_ctx,
                notes=notes,
                recent_digests=recent_digests,
                base_state=base_state,
                l10n=l10n,
                modifier_bundle=modifier_bundle,
                on_progress=on_progress,
            )
            offered_batches.extend(run_batches)
            offered_sources.update(run_sources)
            if submitted is not None:
                break
            if run_idx < _MAX_PLANNER_RUN_ATTEMPTS:
                logger.warning(
                    "Digest generation run {}/{} failed; retrying full pass",
                    run_idx,
                    _MAX_PLANNER_RUN_ATTEMPTS,
                )
                await _emit_progress(
                    on_progress,
                    l10n.sunshine.progress_pass_retry.format(
                        run=run_idx,
                        max_runs=_MAX_PLANNER_RUN_ATTEMPTS,
                    ),
                )
                await asyncio.sleep(_RETRY_BACKOFF_BASE_SEC * run_idx)

        used_fallback = submitted is None
        if submitted is not None:
            base_word = submitted.base_word
            display_word = submitted.display_word
            word_source = submitted.word_source
            html_text = submitted.html_text
        else:
            await _emit_progress(on_progress, l10n.sunshine.progress_fallback)
            sampler_cfg = make_sampler_config(
                taste_count=self._settings.digest.taste_count,
                explore_count=self._settings.digest.explore_count,
            )
            base_word, display_word, word_source = _pick_random_fallback_word(
                space=self._space,
                base_state=base_state,
                sampler_cfg=sampler_cfg,
                offered_sources=offered_sources,
            )
            html_text = _build_fallback_digest(
                l10n=l10n,
                weather_snapshots=weather_ctx.all_snapshots,
                notes=notes,
                display_word=display_word,
            )

        deliver_photo = (
            modifier_bundle.photo
            if not used_fallback and modifier_bundle is not None
            else None
        )
        weather_payload: dict[str, JsonValue] = {
            "snapshots": [snap.model_dump(mode="json") for snap in weather_ctx.all_snapshots],
            "modifiers": (
                list(modifier_bundle.active_kind_values) if modifier_bundle is not None else []
            ),
        }
        if deliver_photo is not None:
            weather_payload["immich_asset_id"] = deliver_photo.asset_id

        return _GeneratedDigest(
            local_now=local_now,
            base_word=base_word,
            display_word=display_word,
            word_source=word_source,
            html_text=html_text,
            used_fallback=used_fallback,
            offered_batches=tuple(tuple(batch) for batch in offered_batches),
            weather_json=json.dumps(weather_payload, ensure_ascii=False),
            deliver_photo=deliver_photo,
        )

    async def generate_and_send_digest(
        self,
        telegram_id: int,
        *,
        digest_type: DigestType = DigestType.MORNING,
        on_progress: ProgressCallback | None = None,
    ) -> DigestDeliveryResult:
        """Generates, persists, and pushes a single-user digest to `telegram_id`."""
        async with self._session_factory() as session:
            user = await UserRepository(session).get_by_telegram_id(telegram_id)
            if user is None:
                msg = f"Target user telegram_id={telegram_id} is not registered in DB"
                raise ValueError(msg)
            recipient = _DigestRecipient(
                user_id=user.id,
                telegram_id=user.telegram_id,
                lang=user.lang,
                is_admin=user.is_admin,
            )

        generated = await self._generate_digest_content(
            lang=recipient.lang,
            on_progress=on_progress,
        )
        digest_id = await self._persist_digest_record(
            owner_user_id=recipient.user_id,
            generated=generated,
            digest_type=digest_type,
        )
        return await self._deliver_to_recipient(
            recipient=recipient,
            digest_id=digest_id,
            generated=generated,
            digest_type=digest_type,
        )

    async def _resolve_scheduled_recipients(self) -> list[_DigestRecipient]:
        """Resolves all active, authorized, non-banned users for the shared morning broadcast."""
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

    async def run_scheduled_morning_digest(self) -> None:
        """APScheduler entrypoint generating ONE morning digest and delivering it to all active users."""
        recipients = await self._resolve_scheduled_recipients()
        if not recipients:
            logger.warning("Skipping scheduled morning digest: no active authorized recipients")
            return

        try:
            generated = await self._generate_digest_content(
                lang=self._settings.telegram.default_language,
            )
            digest_id = await self._persist_digest_record(
                owner_user_id=recipients[0].user_id,
                generated=generated,
                digest_type=DigestType.MORNING,
            )
        except (BotCoreError, SQLAlchemyError, ValueError, OSError):
            logger.exception("Scheduled morning digest generation or persistence failed")
            return

        for recipient in recipients:
            try:
                await self._deliver_to_recipient(
                    recipient=recipient,
                    digest_id=digest_id,
                    generated=generated,
                    digest_type=DigestType.MORNING,
                )
            except (BotCoreError, TelegramAPIError, OSError):
                logger.exception(
                    "Scheduled morning digest delivery failed for telegram_id={}",
                    recipient.telegram_id,
                )
