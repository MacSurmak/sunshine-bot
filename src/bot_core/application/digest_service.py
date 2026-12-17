"""Agentic morning digest orchestration service with blind nickname sampling and fallback.

Responsibility:
    Coordinates hyperlocal weather fetching (MSU Main Building + configured extra cities),
    recent digest history & active `ContextNote` loading, reaction-calibrated blind nickname
    shortlist sampling (`15 taste + 15 explore`, shuffled without `source` tags), the
    multi-step OpenWebUI tool-calling loop (`get_nickname_candidates` -> `submit_digest`),
    persistence of `DailyDigest` & `ShortlistLog`, and delivery via `ScreenManager.push_screen`.

Invariants:
    - Never passes generation params (`temperature`, `top_p`) to OpenWebUI.
    - Enables `use_web_search` and `use_knowledge` strictly on step 1 of the loop.
    - Strips RAG citation brackets (e.g. `[15]`) before saving or sending Telegram HTML.
    - Validates `base_word` strictly against words offered by `get_nickname_candidates`.
    - Falls back to a warm localized weather digest if OpenWebUI or `.npz` is unavailable.

Dependencies:
    asyncio, dataclasses, datetime, html, json, re, secrets, typing, loguru, sqlalchemy,
    bot_core.config.settings, bot_core.domain.sunshine, bot_core.infrastructure.*,
    bot_core.presentation.*.

Extension Point:
    Add Phase 2 tools (e.g. `get_weather(city)` for random city of the day, Immich
    photo attachment, or cartographic map generation) directly into `_DIGEST_TOOLS`.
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
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.keyboards.common_kb import main_menu_kb
from bot_core.presentation.keyboards.sunshine_kb import digest_reaction_kb
from bot_core.presentation.messaging.screen_manager import ScreenManager

_MAX_RESAMPLE_CALLS: Final[int] = 3
_SAMPLER_HISTORY_DAYS: Final[int] = 180
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_SECONDS_PER_DAY: Final[float] = 86400.0
_RAG_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"\s*\[\d+\]")
_FALLBACK_WORD: Final[str] = "fallback"

_SYSTEM_PROMPT: Final[str] = (
    "You write a short, warm, vivid morning Telegram message in Russian for the user's "
    "girlfriend (a cartographer / GIS specialist who lives at MSU Main Building / Vorobyovy Gory).\n"
    "Mandatory workflow:\n"
    "1. Call `get_nickname_candidates` first to receive 30 Russian nouns.\n"
    "2. Pick ONE noun that genuinely sparks a warm, playful, or charming opening "
    "(you may adapt its grammatical form in `display_word`, e.g. feminine or diminutive, "
    "while keeping the exact dictionary word in `base_word`). If none of the 30 words "
    "clicks, you may call `get_nickname_candidates` again (up to 3 times total).\n"
    "3. Call `submit_digest(base_word, display_word, html_text)` with the final Telegram HTML.\n"
    "Style rules:\n"
    "- Write strictly in natural Russian (zero English words, zero markdown, zero `[1]` citations).\n"
    "- Allowed HTML tags ONLY: `<b>`, `<i>`, `<u>`, `<s>`, `<code>`.\n"
    "- Keep it concise (4 to 7 sentences): greeting with the chosen nickname, practical weather "
    "takeaway for Vorobyovy Gory + brief contrast with Kirov/Noyabrsk, weave in any active "
    "notes/reminders naturally, and optionally one crisp fresh geography/cartography/earth-science "
    "fact if web search surfaced something genuinely interesting today.\n"
    "- Vary tone and structure naturally based on recent history; never repeat recent openings."
)

_DIGEST_TOOLS: Final[list[ToolSchema]] = [
    {
        "type": "function",
        "function": {
            "name": "get_nickname_candidates",
            "description": (
                "Returns 30 candidate Russian nouns for today's affectionate morning nickname. "
                "May be called up to 3 times if you want a fresh batch."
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
            "description": "Submits the finished morning Telegram HTML digest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_word": {
                        "type": "string",
                        "description": (
                            "Exact unmodified word copied verbatim from get_nickname_candidates."
                        ),
                    },
                    "display_word": {
                        "type": "string",
                        "description": (
                            "Form of the nickname actually used in html_text "
                            "(may be inflected or adapted organically)."
                        ),
                    },
                    "html_text": {
                        "type": "string",
                        "description": "Final Telegram HTML message text in Russian.",
                    },
                },
                "required": ["base_word", "display_word", "html_text"],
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


def _format_user_prompt(
    *,
    local_now: datetime,
    weather_snapshots: list[WeatherSnapshot],
    notes: list[ContextNote],
    recent_digests: list[DailyDigest],
    web_search_enabled: bool,
) -> str:
    """Assembles the dynamic user context block for the morning digest prompt."""
    lines: list[str] = [
        f"Current local date and time (MSK): {local_now.strftime('%Y-%m-%d %H:%M (%A)')}",
        "",
        "Weather right now:",
    ]
    if weather_snapshots:
        for snap in weather_snapshots:
            lines.append(f"- {snap.to_prompt_line()}")
    else:
        lines.append("- Live weather temporarily unavailable.")

    lines.append("")
    lines.append("Active notes & reminders:")
    if notes:
        for note in notes:
            when_parts: list[str] = []
            if note.event_date is not None:
                when_parts.append(note.event_date.isoformat())
            if note.event_time is not None:
                when_parts.append(note.event_time.strftime("%H:%M"))
            when_str = " ".join(when_parts) if when_parts else "ongoing"
            lines.append(f"- [{when_str}] {note.summary}")
    else:
        lines.append("- None.")

    lines.append("")
    lines.append("Recent digests and reactions (avoid repeating phrasing or themes):")
    if recent_digests:
        for item in recent_digests:
            snippet = " ".join(item.html_text.split())[:140]
            lines.append(
                f"- word={item.display_word} ({item.base_word}), "
                f"reaction={item.reaction}: {snippet}"
            )
    else:
        lines.append("- First digest (no history yet).")

    if web_search_enabled:
        lines.append("")
        lines.append(
            "Optional: if you want, you may use one genuinely fresh news fact in "
            "geography, cartography, glaciers, space/earth observation, or nature from "
            "today's web search results. Do not include citation numbers or raw URLs."
        )

    lines.append("")
    lines.append("Now call `get_nickname_candidates` and then `submit_digest`.")
    return "\n".join(lines)


def _build_fallback_digest(
    *,
    l10n: LexiconSchema,
    weather_snapshots: list[WeatherSnapshot],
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
    """Generates, persists, and delivers daily digests with blind nickname learning."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        weather_client: OpenWeatherClient,
        llm_client: OpenWebUiClient,
        screen_manager: ScreenManager,
        settings: Settings,
        nickname_space: NicknameSpace | None,
    ) -> None:
        self._session_factory = session_factory
        self._weather = weather_client
        self._llm = llm_client
        self._screen_manager = screen_manager
        self._settings = settings
        self._space = nickname_space

    async def _fetch_all_weather(self) -> list[WeatherSnapshot]:
        """Fetches home coordinates and all configured extra cities concurrently."""
        home = self._settings.weather.home
        tasks = [
            self._weather.get_by_coords(lat=home.lat, lon=home.lon, label=home.label),
            *[
                self._weather.get_by_city(city.query, label=city.label)
                for city in self._settings.weather.extra_cities
            ],
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        snapshots: list[WeatherSnapshot] = []
        for item in results:
            if isinstance(item, WeatherSnapshot):
                snapshots.append(item)
            elif isinstance(item, WeatherClientError):
                logger.warning("Weather fetch skipped during digest: {}", item)
            elif isinstance(item, BaseException):
                logger.warning("Unexpected weather error during digest: {}", item)
        return snapshots

    async def _run_agent_loop(
        self,
        *,
        local_now: datetime,
        weather_snapshots: list[WeatherSnapshot],
        notes: list[ContextNote],
        recent_digests: list[DailyDigest],
        base_state: SamplerState,
    ) -> tuple[_SubmittedDigest | None, list[list[str]]]:
        """Executes the OpenWebUI tool-calling loop and returns submitted digest + shortlists."""
        if self._space is None:
            logger.warning("NicknameSpace is not loaded; falling back to weather-only digest")
            return None, []

        sampler_cfg = make_sampler_config(
            taste_count=self._settings.digest.taste_count,
            explore_count=self._settings.digest.explore_count,
        )
        messages: list[ChatMessage] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _format_user_prompt(
                    local_now=local_now,
                    weather_snapshots=weather_snapshots,
                    notes=notes,
                    recent_digests=recent_digests,
                    web_search_enabled=self._settings.llm.enable_web_search,
                ),
            },
        ]

        session_excluded: set[int] = set(base_state.session_excluded)
        offered_sources: dict[str, str] = {}
        offered_batches: list[list[str]] = []
        candidate_calls = 0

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
                                        "Maximum shortlist resamples reached. "
                                        "Choose one word from the candidates already shown "
                                        "and call submit_digest."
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
                                {"error": "base_word, display_word, and html_text must be strings"},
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
                                        f"base_word '{base_word}' was not in "
                                        "get_nickname_candidates. Pick an exact word "
                                        "from the offered list."
                                    )
                                },
                            )
                        )
                        continue

                    cleaned_html = strip_rag_citations(raw_html)
                    return (
                        _SubmittedDigest(
                            base_word=base_word,
                            display_word=display_word,
                            word_source=offered_sources[base_word],
                            html_text=cleaned_html,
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
        """Generates, persists, and pushes a digest to `telegram_id`."""
        now_utc = datetime.now(tz=UTC)
        local_now = now_utc.astimezone(self._settings.tz)
        local_today = local_now.date()

        weather_snapshots = await self._fetch_all_weather()

        async with self._session_factory() as session:
            user_repo = UserRepository(session)
            sunshine_repo = SunshineRepository(session)

            user = await user_repo.get_by_telegram_id(telegram_id)
            if user is None:
                msg = f"Target user telegram_id={telegram_id} is not registered in DB"
                raise ValueError(msg)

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

            user_id = user.id
            user_lang = user.lang
            is_admin = user.is_admin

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
            weather_snapshots=weather_snapshots,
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
                weather_snapshots=weather_snapshots,
                notes=notes,
            )

        weather_json = json.dumps(
            [snap.model_dump(mode="json") for snap in weather_snapshots],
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
