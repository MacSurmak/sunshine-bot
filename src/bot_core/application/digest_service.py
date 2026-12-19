"""Single-agent digest service with KV-cache-friendly tool loop, DB places, and geo telemetry.

Responsibility:
    Coordinates:
    1. DB-backed saved places (`SavedPlace` with switchable `is_current=True` focus).
    2. Concurrent live weather fetching, current-location Air Quality (AQI), exact
       astronomical daylight delta vs yesterday, and NOAA planetary Kp-index.
    3. Recent digest history & active `ContextNote` loading (omitted from prompt when empty).
    4. Single-pass agent loop over ONE static system prompt (`prompts/digest_agent.md`)
       so every tool-calling step reuses the KV-cache prefix: blind nickname sampling
       (`get_nickname_candidates` up to 3x), SearXNG web search (`search_web` up to 6x),
       and final delivery via `submit_digest(base_word, display_word, html_text)`.
    5. Telegram HTML sanitization, persistence of `DailyDigest`, `DigestDelivery`, and
       `ShortlistLog`, and broadcast delivery via `ScreenManager.push_screen`.

Invariants:
    - Zero hardcoded prompts in Python; the single system prompt lives in `prompts/digest_agent.md`.
    - Never substitutes another saved city when the `is_current=True` place fails weather fetch.
    - Sanitizes Telegram HTML (strips RAG `[15]` citations, code fences, unsupported tags,
      and auto-closes unbalanced inline tags) before persisting or sending.
    - Validates `base_word` strictly against words offered by `get_nickname_candidates`.
    - Fails fast with `DigestGenerationError` if the agent or prompt loader fails.

Dependencies:
    asyncio, dataclasses, datetime, html, html.parser, json, re, secrets, typing, loguru,
    sqlalchemy, bot_core.config.settings, bot_core.domain.sunshine,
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
    GeoTelemetryClient,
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
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.keyboards.sunshine_kb import digest_reaction_kb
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

_CORE_AGENT_TOOLS: Final[tuple[ToolSchema, ...]] = (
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
            "name": "submit_digest",
            "description": (
                "Передаёт выбранное прозвище и готовый финальный текст утреннего дайджеста "
                "в формате Telegram HTML."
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
                    "html_text": {
                        "type": "string",
                        "description": (
                            "Готовый текст утреннего сообщения на русском (140-210 слов, 4-5 абзацев) "
                            "с базовой строчной разметкой Telegram HTML."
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


class DigestGenerationError(BotCoreError):
    """Raised when the single-agent digest loop fails to produce a valid digest."""


@dataclass(frozen=True)
class DigestDeliveryResult:
    """Structured outcome of generating, persisting, and sending a digest."""

    digest_id: int
    base_word: str
    display_word: str
    word_source: str
    html_text: str


@dataclass(frozen=True)
class _SubmittedDigest:
    """Validated digest returned by the single-agent loop via `submit_digest`."""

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
            "(точка мира, наука о Земле, этот день в истории) — без ссылок и сносок в тексте."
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
        self._searxng = searxng_client
        self._modifiers = modifier_orchestrator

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
    ) -> tuple[dict[str, JsonValue] | None, int]:
        """Samples a blind shortlist batch and updates session tracking state."""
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

    def _resolve_agent_tools(
        self,
        *,
        use_native_search: bool,
    ) -> tuple[ToolSchema, ...]:
        """Selects the active agent toolset (`get_nickname_candidates`, `submit_digest`, optional `search_web`)."""
        return (*_CORE_AGENT_TOOLS, *_SEARCH_WEB_TOOLS) if use_native_search else _CORE_AGENT_TOOLS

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
        reply_markup = digest_reaction_kb(l10n, digest_id=digest_id, is_admin=recipient.is_admin)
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
            digest_type.value,
            digest_id,
            recipient.telegram_id,
            generated.base_word,
            generated.word_source,
        )
        return DigestDeliveryResult(
            digest_id=digest_id,
            base_word=generated.base_word,
            display_word=generated.display_word,
            word_source=generated.word_source,
            html_text=generated.html_text,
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
        """Executes the single-pass KV-cache-friendly agent loop ending with `submit_digest`."""
        agent_prompt = await self._load_agent_prompt()

        factual_context = _format_factual_context(
            local_now=local_now,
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
            await _emit_progress(
                on_progress,
                l10n.sunshine.progress_agent_step.format(step=step),
            )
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
                on_progress=on_progress,
            )
            if response is None:
                logger.warning("Digest agent step {} failed after retries", step)
                return None, offered_batches, offered_sources

            messages.append(response.to_assistant_message())
            if not response.tool_calls:
                logger.warning(
                    "Digest agent step {} returned no tool calls; nudging to continue",
                    step,
                )
                await _emit_progress(on_progress, l10n.sunshine.progress_agent_nudge)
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
                        l10n.sunshine.progress_agent_nicknames.format(batch=candidate_calls),
                    )
                    messages.append(make_tool_result_message(call.call_id, nick_payload))
                    continue

                if call.name == "search_web":
                    await _emit_progress(
                        on_progress,
                        l10n.sunshine.progress_agent_search.format(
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

                if call.name == "submit_digest":
                    submitted, submit_err = _validate_submitted_digest(call.arguments, offered_sources)
                    if submitted is None:
                        await _emit_progress(on_progress, l10n.sunshine.progress_agent_fix)
                        messages.append(
                            make_tool_result_message(
                                call.call_id,
                                {"error": submit_err if submit_err is not None else "Invalid digest"},
                            )
                        )
                        continue
                    await _emit_progress(
                        on_progress,
                        l10n.sunshine.progress_digest_ready.format(word=submitted.display_word),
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
        for run_idx in range(1, _MAX_AGENT_RUN_ATTEMPTS + 1):
            submitted, run_batches, _run_sources = await self._run_agent_loop(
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
            if submitted is not None:
                break
            if run_idx < _MAX_AGENT_RUN_ATTEMPTS:
                logger.warning(
                    "Digest generation run {}/{} failed; retrying full pass",
                    run_idx,
                    _MAX_AGENT_RUN_ATTEMPTS,
                )
                await _emit_progress(
                    on_progress,
                    l10n.sunshine.progress_pass_retry.format(
                        run=run_idx,
                        max_runs=_MAX_AGENT_RUN_ATTEMPTS,
                    ),
                )
                await asyncio.sleep(_RETRY_BACKOFF_BASE_SEC * run_idx)

        if submitted is None:
            msg = f"Digest agent failed to submit a valid digest after {_MAX_AGENT_RUN_ATTEMPTS} attempts"
            raise DigestGenerationError(msg)

        deliver_photo = modifier_bundle.photo if modifier_bundle is not None else None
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
            base_word=submitted.base_word,
            display_word=submitted.display_word,
            word_source=submitted.word_source,
            html_text=submitted.html_text,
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
        except (BotCoreError, SQLAlchemyError):
            logger.exception("Scheduled morning digest generation or persistence failed")
            return
        except (ValueError, OSError):
            logger.exception("Scheduled morning digest runtime preparation failed")
            return

        for recipient in recipients:
            try:
                await self._deliver_to_recipient(
                    recipient=recipient,
                    digest_id=digest_id,
                    generated=generated,
                    digest_type=DigestType.MORNING,
                )
            except (BotCoreError, TelegramAPIError):
                logger.exception(
                    "Scheduled morning digest delivery failed for telegram_id={}",
                    recipient.telegram_id,
                )
            except OSError:
                logger.exception(
                    "Scheduled morning digest I/O delivery failed for telegram_id={}",
                    recipient.telegram_id,
                )
