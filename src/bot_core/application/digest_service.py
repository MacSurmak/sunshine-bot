"""Two-pass agentic morning digest service with external Russian prompts, DB places, and geo telemetry.

Responsibility:
    Coordinates:
    1. DB-backed saved places (`SavedPlace` with switchable `is_current=True` focus).
    2. Concurrent live weather fetching, current-location Air Quality (AQI), exact
       astronomical daylight delta vs yesterday, and NOAA planetary Kp-index.
    3. Recent digest history & active `ContextNote` loading (omitted from prompt when empty).
    4. Pass 1 (Author): external `prompts/digest_author.md`, blind nickname sampling
       (`get_nickname_candidates` up to 3x), optional random world spot live weather
       (`get_world_spot_weather`), and `submit_digest(base_word, display_word, html_text)`.
    5. Pass 2 (Editor): external `prompts/digest_editor.md` reviewing and rewriting the
       draft into clean, natural Russian Telegram HTML via `finalize_digest(html_text)`.
    6. Persistence of `DailyDigest` & `ShortlistLog` and delivery via `ScreenManager.push_screen`.

Invariants:
    - Zero hardcoded prompts in Python; all system prompts live in `prompts/*.md`.
    - Never passes generation params (`temperature`, `top_p`) to OpenWebUI.
    - Enables `use_web_search` and `use_knowledge` strictly on step 1 of Pass 1.
    - Strips RAG citation brackets (e.g. `[15]`) before saving or sending Telegram HTML.
    - Validates `base_word` strictly against words offered by `get_nickname_candidates`.
    - Falls back cleanly to Pass 1 draft if Pass 2 fails, and to localized weather digest
      if Pass 1 / OpenWebUI / `.npz` is unavailable.

Dependencies:
    asyncio, dataclasses, datetime, html, json, re, secrets, typing, loguru, sqlalchemy,
    bot_core.config.settings, bot_core.domain.sunshine, bot_core.infrastructure.*,
    bot_core.presentation.*.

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
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot_core.config.settings import Settings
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
    pick_random_world_spot,
)
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    JsonValue,
    LlmClientError,
    OpenWebUiClient,
    ToolSchema,
    make_tool_result_message,
)
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherSnapshot,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    DISLIKE_WEIGHT,
    HEART_WEIGHT,
    LAUGH_WEIGHT,
    NicknameSpace,
    ReactionRecord,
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
_SAMPLER_HISTORY_DAYS: Final[int] = 180
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_SECONDS_PER_DAY: Final[float] = 86400.0
_KP_MENTION_THRESHOLD: Final[float] = 4.0
_RAG_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"\s*\[\d+\]")
_FALLBACK_WORD: Final[str] = "fallback"
_AUTHOR_PROMPT_NAME: Final[str] = "digest_author"
_EDITOR_PROMPT_NAME: Final[str] = "digest_editor"

_WEEKDAYS_RU: Final[tuple[str, ...]] = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)

_DIGEST_TOOLS: Final[list[ToolSchema]] = [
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
            "name": "get_world_spot_weather",
            "description": (
                "Возвращает случайную географически интересную точку мира, её координаты, "
                "географическую особенность и реальную погоду там прямо сейчас."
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
            "description": "Отправляет готовый черновик утреннего дайджеста в Telegram HTML.",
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
                            "Форма прозвища, использованная в тексте "
                            "(может быть естественно адаптирована по роду/падежу)."
                        ),
                    },
                    "html_text": {
                        "type": "string",
                        "description": "Текст утреннего сообщения в Telegram HTML на русском.",
                    },
                },
                "required": ["base_word", "display_word", "html_text"],
                "additionalProperties": False,
            },
        },
    },
]

_EDITOR_TOOLS: Final[list[ToolSchema]] = [
    {
        "type": "function",
        "function": {
            "name": "finalize_digest",
            "description": "Возвращает отредактированный чистовой Telegram HTML дайджеста.",
            "parameters": {
                "type": "object",
                "properties": {
                    "html_text": {
                        "type": "string",
                        "description": "Финальный чистый Telegram HTML на естественном русском.",
                    },
                },
                "required": ["html_text"],
                "additionalProperties": False,
            },
        },
    },
]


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
class _SubmittedDigest:
    """Validated payload returned by the model via `submit_digest`."""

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


def strip_rag_citations(text: str) -> str:
    """Removes inline OpenWebUI RAG citation markers like `[15]` from Telegram HTML."""
    cleaned = _RAG_CITATION_RE.sub("", text)
    return cleaned.strip()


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


def _format_daylight_delta_ru(delta_min: int) -> str:
    if delta_min > 0:
        return f"+{delta_min} мин к вчерашнему дню"
    if delta_min < 0:
        return f"{delta_min} мин к вчерашнему дню"
    return "без изменений к вчерашнему дню (около солнцестояния)"


def _format_user_prompt(
    *,
    local_now: datetime,
    weather_ctx: _WeatherContext,
    notes: list[ContextNote],
    recent_digests: list[DailyDigest],
    web_search_enabled: bool,
) -> str:
    """Assembles the 100% Russian dynamic context block for the author pass."""
    weekday = _WEEKDAYS_RU[local_now.weekday()]
    lines: list[str] = [
        f"Текущая дата и время (МСК): {local_now.strftime('%d.%m.%Y %H:%M')} ({weekday})",
        "",
    ]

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
        for snap in weather_ctx.contrast_snapshots:
            lines.append(f"- {snap.to_prompt_line()}")

    if weather_ctx.kp_index is not None and weather_ctx.kp_index >= _KP_MENTION_THRESHOLD:
        lines.append("")
        lines.append(f"Геомагнитная обстановка: {describe_kp_index(weather_ctx.kp_index)}")

    if notes:
        lines.append("")
        lines.append("Активные заметки и напоминания (обязательно органично вплети):")
        for note in notes:
            when_parts: list[str] = []
            if note.event_date is not None:
                when_parts.append(note.event_date.strftime("%d.%m.%Y"))
            if note.event_time is not None:
                when_parts.append(note.event_time.strftime("%H:%M"))
            when_str = " ".join(when_parts) if when_parts else "актуально сейчас"
            lines.append(f"- [{when_str}] {note.summary}")

    if recent_digests:
        lines.append("")
        lines.append("Недавние дайджесты и реакции (не повторяй заходы и формулировки):")
        for item in recent_digests:
            snippet = " ".join(item.html_text.split())[:140]
            lines.append(
                f"- слово={item.display_word} ({item.base_word}), "
                f"реакция={item.reaction}: {snippet}"
            )

    if web_search_enabled:
        lines.append("")
        lines.append(
            "Опционально: если поиск принёс действительно свежую новость из географии, "
            "картографии, гляциологии или космоса, можешь аккуратно упомянуть её без ссылок и `[1]`."
        )

    lines.append("")
    lines.append(
        "Вызови `get_nickname_candidates`, при желании `get_world_spot_weather`, "
        "и затем отправь черновик через `submit_digest`."
    )
    return "\n".join(lines)


def _build_fallback_digest(
    *,
    l10n: LexiconSchema,
    weather_snapshots: tuple[WeatherSnapshot, ...],
    notes: list[ContextNote],
) -> str:
    """Builds a clean localized fallback morning digest when the LLM is unavailable."""
    parts: list[str] = [l10n.sunshine.digest_fallback_header]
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
    ) -> None:
        self._session_factory = session_factory
        self._weather = weather_client
        self._llm = llm_client
        self._prompts = prompt_loader
        self._screen_manager = screen_manager
        self._settings = settings
        self._space = nickname_space
        self._geo = geo_client

    async def _fetch_place_weather(self, place: SavedPlace) -> WeatherSnapshot:
        """Fetches weather for a DB-backed `SavedPlace` by coordinates or city query."""
        if place.lat is not None and place.lon is not None:
            return await self._weather.get_by_coords(
                lat=place.lat,
                lon=place.lon,
                label=place.name,
            )
        query = place.query_city or place.name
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

    async def _fetch_random_world_spot_payload(self) -> dict[str, JsonValue]:
        """Picks a random curated world spot and fetches its live OpenWeather snapshot."""
        spot = pick_random_world_spot()
        try:
            snap = await self._weather.get_by_coords(
                lat=spot.lat,
                lon=spot.lon,
                label=spot.name,
            )
        except WeatherClientError as exc:
            logger.debug("World spot weather unavailable for '{}': {}", spot.name, exc)
            return {
                "name": spot.name,
                "region": spot.region,
                "geo_hint": spot.geo_hint,
                "weather": "данные временно недоступны",
            }
        return {
            "name": spot.name,
            "region": spot.region,
            "lat": round(spot.lat, 2),
            "lon": round(spot.lon, 2),
            "geo_hint": spot.geo_hint,
            "weather": snap.to_prompt_line(),
        }

    async def _run_editor_pass(
        self,
        *,
        draft: _SubmittedDigest,
        context_summary: str,
        world_spot_fact: str | None,
    ) -> str:
        """Runs Pass 2 editorial critique & rewrite; falls back cleanly to Pass 1 draft."""
        try:
            editor_prompt = await self._prompts.read(_EDITOR_PROMPT_NAME)
        except PromptLoadError as exc:
            logger.warning("Editor prompt unavailable, keeping Pass 1 draft: {}", exc)
            return draft.html_text

        editor_user_parts: list[str] = [
            f"Выбранное прозвище: {draft.display_word} (словарная форма: {draft.base_word})",
            "",
            "Исходная фактическая сводка (для проверки цифр и географии):",
            context_summary,
        ]
        if world_spot_fact:
            editor_user_parts.extend(["", f"Случайная точка мира: {world_spot_fact}"])
        editor_user_parts.extend(
            [
                "",
                "Черновик дайджеста для вычитки и переписывания начисто:",
                draft.html_text,
            ]
        )

        messages: list[ChatMessage] = [
            {"role": "system", "content": editor_prompt},
            {"role": "user", "content": "\n".join(editor_user_parts)},
        ]
        try:
            response = await self._llm.complete(
                messages,
                tools=_EDITOR_TOOLS,
                use_web_search=False,
                use_knowledge=False,
            )
        except LlmClientError as exc:
            logger.warning("Digest editor pass failed, keeping Pass 1 draft: {}", exc)
            return draft.html_text

        for call in response.tool_calls:
            if call.name == "finalize_digest":
                raw_html = call.arguments.get("html_text")
                if isinstance(raw_html, str) and raw_html.strip():
                    return strip_rag_citations(raw_html)

        logger.warning("Digest editor did not call finalize_digest, keeping Pass 1 draft")
        return draft.html_text

    async def _load_author_prompt(self) -> str | None:
        """Loads the external author system prompt, logging cleanly on failure."""
        if self._space is None:
            logger.warning("NicknameSpace is not loaded; falling back to weather-only digest")
            return None
        try:
            return await self._prompts.read(_AUTHOR_PROMPT_NAME)
        except PromptLoadError as exc:
            logger.error("Author prompt load failed: {}", exc)
            return None

    async def _run_agent_loop(
        self,
        *,
        local_now: datetime,
        weather_ctx: _WeatherContext,
        notes: list[ContextNote],
        recent_digests: list[DailyDigest],
        base_state: SamplerState,
    ) -> tuple[_SubmittedDigest | None, list[list[str]]]:
        """Executes Pass 1 (Author) tool loop followed by Pass 2 (Editor) refinement."""
        author_prompt = await self._load_author_prompt()
        if self._space is None or author_prompt is None:
            return None, []

        user_prompt = _format_user_prompt(
            local_now=local_now,
            weather_ctx=weather_ctx,
            notes=notes,
            recent_digests=recent_digests,
            web_search_enabled=self._settings.llm.enable_web_search,
        )

        sampler_cfg = make_sampler_config(
            taste_count=self._settings.digest.taste_count,
            explore_count=self._settings.digest.explore_count,
        )
        messages: list[ChatMessage] = [
            {"role": "system", "content": author_prompt},
            {"role": "user", "content": user_prompt},
        ]

        session_excluded: set[int] = set(base_state.session_excluded)
        offered_sources: dict[str, str] = {}
        offered_batches: list[list[str]] = []
        candidate_calls = 0
        world_spot_fact: str | None = None

        for step in range(1, self._settings.llm.max_tool_steps + 1):
            use_web = step == 1 and self._settings.llm.enable_web_search
            use_kb = step == 1 and bool(self._settings.llm.knowledge_collection_id.strip())
            try:
                response = await self._llm.complete(
                    messages,
                    tools=_DIGEST_TOOLS,
                    use_web_search=use_web,
                    use_knowledge=use_kb,
                )
            except LlmClientError as exc:
                logger.warning("Digest LLM step {} failed: {}", step, exc)
                return None, offered_batches

            messages.append(response.to_assistant_message())
            if not response.tool_calls:
                logger.warning("Digest LLM stopped at step {} without calling submit_digest", step)
                return None, offered_batches

            for call in response.tool_calls:
                if call.name == "get_nickname_candidates":
                    if candidate_calls >= _MAX_RESAMPLE_CALLS:
                        messages.append(
                            make_tool_result_message(
                                call.call_id,
                                {
                                    "error": (
                                        "Достигнут лимит перегенераций списка. Выбери одно слово "
                                        "из уже показанных кандидатов и вызови submit_digest."
                                    )
                                },
                            )
                        )
                        continue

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
                        return None, offered_batches

                    candidate_calls += 1
                    for cand in shortlist.candidates:
                        session_excluded.add(cand.index)
                    offered_sources.update(shortlist.source_by_word)
                    batch_words = list(shortlist.blind_words)
                    offered_batches.append(batch_words)

                    blind_json: list[JsonValue] = list(batch_words)
                    messages.append(
                        make_tool_result_message(
                            call.call_id,
                            {
                                "candidates": blind_json,
                                "resamples_remaining": _MAX_RESAMPLE_CALLS - candidate_calls,
                            },
                        )
                    )
                    continue

                if call.name == "get_world_spot_weather":
                    spot_payload = await self._fetch_random_world_spot_payload()
                    world_spot_fact = (
                        f"{spot_payload.get('name')} ({spot_payload.get('region')}): "
                        f"{spot_payload.get('weather')} — {spot_payload.get('geo_hint')}"
                    )
                    messages.append(make_tool_result_message(call.call_id, spot_payload))
                    continue

                if call.name == "submit_digest":
                    raw_base = call.arguments.get("base_word")
                    raw_display = call.arguments.get("display_word")
                    raw_html = call.arguments.get("html_text")
                    if (
                        not isinstance(raw_base, str)
                        or not isinstance(raw_display, str)
                        or not isinstance(raw_html, str)
                        or not raw_html.strip()
                    ):
                        messages.append(
                            make_tool_result_message(
                                call.call_id,
                                {"error": "base_word, display_word и html_text должны быть строками"},
                            )
                        )
                        continue

                    base_word = raw_base.strip()
                    display_word = raw_display.strip() or base_word
                    if base_word not in offered_sources:
                        messages.append(
                            make_tool_result_message(
                                call.call_id,
                                {
                                    "error": (
                                        f"Слово '{base_word}' отсутствует в списке "
                                        "get_nickname_candidates. Возьми точное слово из списка."
                                    )
                                },
                            )
                        )
                        continue

                    draft = _SubmittedDigest(
                        base_word=base_word,
                        display_word=display_word,
                        word_source=offered_sources[base_word],
                        html_text=strip_rag_citations(raw_html),
                    )
                    refined_html = await self._run_editor_pass(
                        draft=draft,
                        context_summary=user_prompt,
                        world_spot_fact=world_spot_fact,
                    )
                    return (
                        _SubmittedDigest(
                            base_word=draft.base_word,
                            display_word=draft.display_word,
                            word_source=draft.word_source,
                            html_text=refined_html,
                        ),
                        offered_batches,
                    )

                messages.append(
                    make_tool_result_message(
                        call.call_id,
                        {"error": f"Unknown tool: {call.name}"},
                    )
                )

        logger.warning(
            "Digest LLM exceeded max_tool_steps={} without submit_digest",
            self._settings.llm.max_tool_steps,
        )
        return None, offered_batches

    async def generate_and_send_digest(
        self,
        telegram_id: int,
        *,
        digest_type: DigestType = DigestType.MORNING,
    ) -> DigestDeliveryResult:
        """Generates, edits, persists, and pushes a digest to `telegram_id`."""
        now_utc = datetime.now(tz=UTC)
        local_now = now_utc.astimezone(self._settings.tz)
        local_today = local_now.date()

        async with self._session_factory() as session:
            user_repo = UserRepository(session)
            sunshine_repo = SunshineRepository(session)

            user = await user_repo.get_by_telegram_id(telegram_id)
            if user is None:
                msg = f"Target user telegram_id={telegram_id} is not registered in DB"
                raise ValueError(msg)

            places = await sunshine_repo.ensure_default_places(self._settings.weather)
            notes = await sunshine_repo.list_relevant_notes(ref_date=local_today, horizon_days=2)
            recent_digests = await sunshine_repo.list_recent_digests(
                user.id,
                limit=self._settings.digest.history_context_days,
            )
            since_180 = now_utc - timedelta(days=_SAMPLER_HISTORY_DAYS)
            sampler_digests = await sunshine_repo.list_digests_since(user.id, since_180)
            cooldown_words = await sunshine_repo.get_recent_shortlist_words(
                ref_date=local_today,
                cooldown_days=_SHORTLIST_COOLDOWN_DAYS,
            )
            await session.commit()

            user_id = user.id
            user_lang = user.lang
            is_admin = user.is_admin

        weather_ctx = await self._collect_weather_context(places=places, local_date=local_now)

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

        submitted, offered_batches = await self._run_agent_loop(
            local_now=local_now,
            weather_ctx=weather_ctx,
            notes=notes,
            recent_digests=recent_digests,
            base_state=base_state,
        )

        l10n = self._screen_manager.lexicon_for(user_lang)
        used_fallback = submitted is None
        if submitted is not None:
            base_word = submitted.base_word
            display_word = submitted.display_word
            word_source = submitted.word_source
            html_text = submitted.html_text
        else:
            base_word = _FALLBACK_WORD
            display_word = _FALLBACK_WORD
            word_source = _FALLBACK_WORD
            html_text = _build_fallback_digest(
                l10n=l10n,
                weather_snapshots=weather_ctx.all_snapshots,
                notes=notes,
            )

        weather_json = json.dumps(
            [snap.model_dump(mode="json") for snap in weather_ctx.all_snapshots],
            ensure_ascii=False,
        )

        async with self._session_factory() as session:
            sunshine_repo = SunshineRepository(session)
            for batch in offered_batches:
                await sunshine_repo.log_shortlist(local_today, batch)
            record = await sunshine_repo.create_digest(
                user_id=user_id,
                digest_type=digest_type,
                base_word=base_word,
                display_word=display_word,
                word_source=word_source,
                html_text=html_text,
                weather_json=weather_json,
            )
            await session.commit()
            digest_id = record.id

        reply_markup = (
            main_menu_kb(l10n, is_admin=is_admin)
            if used_fallback
            else digest_reaction_kb(l10n, digest_id=digest_id, is_admin=is_admin)
        )
        await self._screen_manager.push_screen(
            chat_id=telegram_id,
            text=html_text,
            reply_markup=reply_markup,
        )
        logger.info(
            "Delivered {} digest id={} to telegram_id={} word={} ({}) fallback={}",
            digest_type.value,
            digest_id,
            telegram_id,
            base_word,
            word_source,
            used_fallback,
        )
        return DigestDeliveryResult(
            digest_id=digest_id,
            base_word=base_word,
            display_word=display_word,
            word_source=word_source,
            html_text=html_text,
            used_fallback=used_fallback,
        )

    async def run_scheduled_morning_digest(self) -> None:
        """APScheduler entrypoint sending the morning digest to the configured recipient."""
        target_id = self._settings.digest.target_telegram_id
        if target_id <= 0:
            logger.warning(
                "Skipping scheduled morning digest: digest.target_telegram_id is not configured"
            )
            return
        try:
            await self.generate_and_send_digest(target_id, digest_type=DigestType.MORNING)
        except Exception:
            logger.exception("Scheduled morning digest failed for telegram_id={}", target_id)
