"""Foundational deterministic DAG modifiers: saved places, notes, and weather telemetry.

Responsibility:
    Implements the core data-producing and telemetry-enriching `ModifierAdapter`
    plugins:
    - `SavedPlacesModifier` (`saved_places`): loads DB `saved_places` -> `GEO_TARGETS`.
    - `NotesModifier` (`notes`): loads active DB `ContextNote` reminders -> `COMPOSER_BRIEFS`.
    - `WeatherModifier` (`weather_today` / `weather_tomorrow`): consumes `GEO_TARGETS`,
      collects equal weather + AQI + daylight + 30-year ERA5 climate norm + Kp ->
      `WEATHER_REPORTS` and `COMPOSER_BRIEFS` (so the composer weaves all figures
      and climate norms organically into the letter without a raw table interrupting flow).

Invariants:
    - Strictly implements `ModifierAdapter[PipelineContext]` with zero hidden flags.
    - All DB access runs inside short-lived `async with ctx.session_factory()` blocks.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    typing, bot_core.application.city_telemetry, bot_core.application.pipeline.*,
    bot_core.domain.formatting, bot_core.domain.sunshine,
    bot_core.infrastructure.clients.*, bot_core.infrastructure.db.repos.sunshine_repo.

Extension Point:
    Add new deterministic core modifiers (e.g. calendar events) in this module.
"""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, Field

from bot_core.application.city_telemetry import collect_unified_weather_context
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    NICKNAME_SELECTIONS,
    WEATHER_REPORTS,
    ComposerBrief,
    GeoTarget,
    NicknameSelection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.subagent import SubagentSpec, SubagentTool
from bot_core.application.word_ratings import KNOWN_WORD_GENDERS, resolve_word_gender
from bot_core.domain.formatting import WEEKDAYS_RU, JsonValue, format_russian_date
from bot_core.domain.sunshine import ContextNote, DailyDigest, DigestReaction, WordRating
from bot_core.infrastructure.clients.geo import GeoTelemetryClient
from bot_core.infrastructure.clients.llm import ToolSchema
from bot_core.infrastructure.clients.modifiers import ClimateAnomalyClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    RATING_WEIGHTS,
    NicknameSpace,
    NicknameSpaceStore,
    ReactionRecord,
    SamplerError,
    SamplerState,
    make_sampler_config,
    sample_blind_shortlist,
)

_PRIORITY_NICKNAME: Final[int] = 1
_PRIORITY_WEATHER: Final[int] = 10
_PRIORITY_NOTES: Final[int] = 90
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_MAX_SHORTLIST_CALLS: Final[int] = 4
_NICKNAME_PROMPT_NAME: Final[str] = "subagent_nickname"
_GET_NICKNAME_TOOL_NAME: Final[str] = "get_nickname_candidates"
_GENDER_RU_LABELS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "masc": "мужской род",
        "femn": "женский род",
        "neut": "средний род",
    }
)


class _NicknameSubagentOutput(BaseModel):
    base_word: str = Field(min_length=1, max_length=64)
    display_word: str = Field(min_length=1, max_length=64)


_FAVORITE_RATING_WEIGHTS: Final[MappingProxyType[int, int]] = MappingProxyType({5: 3, 4: 1})
_LIKED_MIN_RATING: Final[int] = 4


def pick_weighted_favorite(
    favorites: Sequence[WordRating],
    *,
    exclude_lemma: str | None = None,
) -> WordRating:
    """Samples one 4/5-rated word with rating-5 weighted 3x over rating-4, avoiding immediate repeat."""
    pool = (
        [item for item in favorites if item.lemma != exclude_lemma]
        if len(favorites) > 1 and exclude_lemma is not None
        else list(favorites)
    )
    active = pool if pool else list(favorites)
    weights = [_FAVORITE_RATING_WEIGHTS.get(item.rating, 1) for item in active]
    total = sum(weights)
    ticket = secrets.randbelow(total)
    acc = 0
    for item, weight in zip(active, weights, strict=True):
        acc += weight
        if ticket < acc:
            return item
    return active[-1]


def build_sampler_state(
    *,
    digests: Sequence[DailyDigest],
    cooldown_words: set[str],
    space: NicknameSpace,
    now_utc: datetime,
    word_ratings: Sequence[WordRating] = (),
) -> SamplerState:
    """Builds `SamplerState` from unified `word_ratings`, recent DB digests, and cooldown words."""
    shown_indices: list[int] = []
    shown_ages: list[float] = []
    likes: list[ReactionRecord] = []
    dislikes: list[ReactionRecord] = []
    rated_indices: set[int] = set()

    for record in word_ratings:
        idx = space.word_to_index.get(record.lemma)
        if idx is None or idx in rated_indices:
            continue
        rated_indices.add(idx)
        updated = record.updated_at
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        age_days = max(0.0, (now_utc - updated).total_seconds() / 86400.0)
        rating_key = str(record.rating)
        if record.rating in (4, 5):
            likes.append(
                ReactionRecord(word_index=idx, weight=RATING_WEIGHTS[rating_key], age_days=age_days)
            )
        elif record.rating in (1, 2):
            dislikes.append(
                ReactionRecord(word_index=idx, weight=RATING_WEIGHTS[rating_key], age_days=age_days)
            )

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
        if idx in rated_indices:
            continue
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

_NOTES_GUIDANCE: Final[str] = (
    "Это напоминания о делах и планах для девушки (или общих планах пары, если это "
    "следует из смысла заметки) — мягко, тепло и естественно напомни ей о них с "
    "точными датами, не переписывая заметки как свои собственные задачи и не оформляя сухим списком."
)

_WEATHER_GUIDANCE: Final[str] = (
    "Указания по погоде: автор находится в том же текущем городе, что и адресат — говори "
    "о текущем месте изнутри, а советы по одежде давай строго для текущего "
    "местонахождения; отслеживаемые города вынеси отдельным коротким абзацем как контраст "
    "без советов по одежде; погоду дополнительных мест из сводок вплетай внутрь их "
    "смысловых абзацев; климатическую норму, отклонение, воздух, давление, ветер, "
    "влажность, световой день и магнитосферу упоминай только когда они примечательны или "
    "влияют на комфорт; ноль градусов пиши без знака плюс."
)


def _format_notes_brief(notes: list[ContextNote]) -> str:
    """Formats active admin context notes into a clean Russian prompt block."""
    lines: list[str] = []
    for note in notes:
        when_parts: list[str] = []
        if note.event_date is not None:
            when_parts.append(
                f"{format_russian_date(note.event_date)} ({WEEKDAYS_RU[note.event_date.weekday()]})"
            )
        if note.event_time is not None:
            when_parts.append(note.event_time.strftime("%H:%M"))
        when_label = f" ({', '.join(when_parts)})" if when_parts else ""
        lines.append(f"- {note.summary}{when_label}")
    return "\n".join(lines)


def _publish_nickname_brief(
    ctx: PipelineContext,
    *,
    modifier_id: str,
    raw_word: str,
    echo_instruction: str,
    summary_prefix: str,
    gender: str = "unknown",
) -> str:
    """Publishes a normalized lowercase plain-text nickname brief (no bold, no capitalization)."""
    word = raw_word.strip().lower()
    gender_ru = _GENDER_RU_LABELS.get(gender)
    gender_clause = (
        f" (грамматический род: {gender_ru} — обязательно согласуй с ним притяжательные "
        "местоимения и прилагательные)"
        if gender_ru is not None
        else ""
    )
    ctx.bus.publish(
        COMPOSER_BRIEFS,
        ComposerBrief(
            modifier_id=modifier_id,
            heading="Прозвище для обращения",
            body=(
                f"Выбранное прозвище: «{word}»{gender_clause}.\n"
                "Вплети это обращение обычным шрифтом со строчной буквы "
                "(без жирного выделения <b> и не с заглавной буквы) в первое приветственное "
                f"{echo_instruction} (не придумывай и не меняй прозвище)."
            ),
            summary_label=f"{summary_prefix} «{word}»",
            priority=_PRIORITY_NICKNAME,
        ),
    )
    return word


async def _resolve_and_publish_pinned_nickname(
    ctx: PipelineContext,
    pinned_store: PinnedNicknameStore | None,
    *,
    modifier_id: str,
    echo_instruction: str,
    space: NicknameSpace | None = None,
) -> bool:
    """Publishes an active pinned nickname brief without consuming `next` in dry-run mode."""
    if pinned_store is None:
        return False
    pinned_word = await pinned_store.resolve_for_digest(
        ctx.local_today,
        consume_next=not ctx.is_dry_run,
    )
    if pinned_word is None:
        return False
    db_gender: str | None = None
    async with ctx.session_factory() as session:
        rating_record = await SunshineRepository(session).get_word_rating(pinned_word)
        if rating_record is not None and rating_record.gender in KNOWN_WORD_GENDERS:
            db_gender = rating_record.gender
    resolved_gender = resolve_word_gender(
        pinned_word,
        explicit_gender=db_gender,
        space=space,
    )
    normalized = pinned_word.strip().lower()
    ctx.bus.publish(
        NICKNAME_SELECTIONS,
        NicknameSelection(
            base_word=normalized,
            display_word=normalized,
            word_source="pinned",
            offered_words=(),
            batches=(),
        ),
    )
    _publish_nickname_brief(
        ctx,
        modifier_id=modifier_id,
        raw_word=normalized,
        echo_instruction=echo_instruction,
        summary_prefix="закреплённое прозвище",
        gender=resolved_gender,
    )
    return True


class NicknameModifier:
    """Self-contained subagent DAG modifier that samples and selects one daily nickname."""

    def __init__(
        self,
        *,
        space: NicknameSpace | NicknameSpaceStore,
        taste_count: int,
        explore_count: int,
        history_context_days: int,
        pinned_store: PinnedNicknameStore | None = None,
    ) -> None:
        self._space_source = space
        self._taste_count = taste_count
        self._explore_count = explore_count
        self._history_context_days = history_context_days
        self._pinned_store = pinned_store

    @property
    def _space(self) -> NicknameSpace:
        if isinstance(self._space_source, NicknameSpaceStore):
            return self._space_source.space
        return self._space_source

    @property
    def id(self) -> str:
        return "nickname"

    @property
    def title_ru(self) -> str:
        return "Прозвище дня"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS, NICKNAME_SELECTIONS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    @property
    def auto_provide(self) -> bool:
        return False

    async def _try_publish_followup_nickname(
        self,
        ctx: PipelineContext,
        repo: SunshineRepository,
        *,
        day_start_utc: datetime,
        day_end_utc: datetime,
    ) -> bool:
        """Handles follow-up daily digests via liked today's word or weighted favorites."""
        if ctx.is_dry_run and ctx.slot_id == "plan_1":
            return False
        primary_today = await repo.get_today_primary_digest(
            start_utc=day_start_utc,
            end_utc=day_end_utc,
        )
        if primary_today is None:
            return False

        primary_record = await repo.get_word_rating(primary_today.base_word)
        primary_rating = (
            primary_record.rating
            if primary_record is not None
            else (
                int(primary_today.reaction)
                if primary_today.reaction in ("1", "2", "3", "4", "5")
                else 0
            )
        )
        if primary_rating >= _LIKED_MIN_RATING:
            base_word = primary_today.base_word.strip().lower()
            stripped_display = primary_today.display_word.strip()
            display_word = (stripped_display if stripped_display else base_word).lower()
            explicit_gender = (
                primary_record.gender
                if primary_record is not None and primary_record.gender in KNOWN_WORD_GENDERS
                else None
            )
            self._publish_selected(
                ctx,
                base_word=base_word,
                display_word=display_word,
                word_source="today_liked",
                explicit_gender=explicit_gender,
            )
            return True

        favorites = await repo.list_word_ratings(min_rating=4)
        if not favorites:
            return False
        last_word = await repo.get_last_digest_word()
        chosen = pick_weighted_favorite(favorites, exclude_lemma=last_word)
        explicit_gender = chosen.gender if chosen.gender in KNOWN_WORD_GENDERS else None
        self._publish_selected(
            ctx,
            base_word=chosen.lemma,
            display_word=chosen.word.strip().lower(),
            word_source="favorite",
            explicit_gender=explicit_gender,
        )
        return True

    async def run(self, ctx: PipelineContext) -> None:
        if await _resolve_and_publish_pinned_nickname(
            ctx,
            self._pinned_store,
            modifier_id=self.id,
            echo_instruction="предложение и один раз естественно перекликнись с ним в тексте",
            space=self._space,
        ):
            return

        now_utc = datetime.now(UTC)
        local_today = ctx.reference_local_dt.date()
        local_tz = ctx.reference_local_dt.tzinfo
        day_start_utc = datetime.combine(local_today, time(0, 0), tzinfo=local_tz).astimezone(UTC)
        day_end_utc = (datetime.combine(local_today, time(0, 0), tzinfo=local_tz) + timedelta(days=1)).astimezone(UTC)

        async with ctx.session_factory() as session:
            repo = SunshineRepository(session)
            if await self._try_publish_followup_nickname(
                ctx,
                repo,
                day_start_utc=day_start_utc,
                day_end_utc=day_end_utc,
            ):
                return

            since_utc = now_utc - timedelta(days=self._history_context_days)
            recent_digests = await repo.list_digests_since(since_utc)
            cooldown_words = await repo.get_recent_shortlist_words(
                ref_date=local_today,
                cooldown_days=_SHORTLIST_COOLDOWN_DAYS,
            )
            all_word_ratings = await repo.list_word_ratings()

        base_state = build_sampler_state(
            digests=recent_digests,
            cooldown_words=cooldown_words,
            space=self._space,
            now_utc=now_utc,
            word_ratings=all_word_ratings,
        )
        already_offered: set[str] = set()
        offered_sources: dict[str, str] = {}
        batches: list[tuple[tuple[str, str], ...]] = []
        sampler_cfg = make_sampler_config(
            taste_count=self._taste_count,
            explore_count=self._explore_count,
        )

        async def _handle_candidates(arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
            del arguments
            if len(batches) >= _MAX_SHORTLIST_CALLS:
                return {
                    "error": (
                        f"Batch limit ({_MAX_SHORTLIST_CALLS}) reached. "
                        "Choose the best word from previously offered batches."
                    )
                }
            extra_excluded = frozenset(
                self._space.word_to_index[w]
                for w in already_offered
                if w in self._space.word_to_index
            )
            effective_state = SamplerState(
                shown_indices=base_state.shown_indices,
                shown_age_days=base_state.shown_age_days,
                likes=base_state.likes,
                dislikes=base_state.dislikes,
                session_excluded=base_state.session_excluded | extra_excluded,
            )
            try:
                shortlist = sample_blind_shortlist(
                    self._space,
                    effective_state,
                    sampler_cfg,
                    seed=secrets.randbits(63),
                )
            except SamplerError as exc:
                return {"error": f"Nickname sampler failed: {exc}"}

            words: list[JsonValue] = list(shortlist.blind_words)
            batch_pairs: list[tuple[str, str]] = []
            for word in shortlist.blind_words:
                source = shortlist.source_by_word.get(word, "explore")
                already_offered.add(word)
                offered_sources[word] = source
                batch_pairs.append((word, source))
            batches.append(tuple(batch_pairs))
            return {
                "candidates": words,
                "remaining_batches": _MAX_SHORTLIST_CALLS - len(batches),
            }

        def _validate_choice(out: _NicknameSubagentOutput) -> str | None:
            if not offered_sources:
                return "Call get_nickname_candidates before calling submit_result."
            base = out.base_word.strip()
            if base not in offered_sources:
                return (
                    f"base_word '{base}' was not in any offered batch. "
                    "Pick an exact word from get_nickname_candidates."
                )
            if not out.display_word.strip():
                return "display_word must not be empty."
            return None

        tool_schema: ToolSchema = {
            "type": "function",
            "function": {
                "name": _GET_NICKNAME_TOOL_NAME,
                "description": (
                    "Return a fresh blind shuffled batch of candidate Russian nouns for the "
                    "nickname. Call this first; call again only if no candidate fits."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        spec = SubagentSpec(
            name=self.id,
            prompt_name=_NICKNAME_PROMPT_NAME,
            output_schema=_NicknameSubagentOutput,
            tools=(
                SubagentTool(
                    name=_GET_NICKNAME_TOOL_NAME,
                    schema=tool_schema,
                    handler=_handle_candidates,
                ),
            ),
            max_steps=6,
            post_validate=_validate_choice,
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=(
                f"Выпуск: {ctx.slot_label}. "
                "Запроси `get_nickname_candidates`, выбери одно подходящее прозвище и "
                "вызови `submit_result`."
            ),
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )
        base_word = result.base_word.strip()
        display_word = result.display_word.strip().lower()
        word_source = offered_sources[base_word]

        ctx.bus.publish(
            NICKNAME_SELECTIONS,
            NicknameSelection(
                base_word=base_word,
                display_word=display_word,
                word_source=word_source,
                offered_words=tuple(sorted(already_offered)),
                batches=tuple(batches),
            ),
        )
        resolved_gender = resolve_word_gender(display_word, space=self._space)
        if resolved_gender == "unknown":
            resolved_gender = resolve_word_gender(base_word, space=self._space)
        _publish_nickname_brief(
            ctx,
            modifier_id=self.id,
            raw_word=display_word,
            echo_instruction="предложение и один раз естественно перекликнись с ним в тексте",
            summary_prefix="прозвище",
            gender=resolved_gender,
        )

    def _publish_selected(
        self,
        ctx: PipelineContext,
        *,
        base_word: str,
        display_word: str,
        word_source: str,
        explicit_gender: str | None = None,
    ) -> None:
        ctx.bus.publish(
            NICKNAME_SELECTIONS,
            NicknameSelection(
                base_word=base_word,
                display_word=display_word,
                word_source=word_source,
                offered_words=(),
                batches=(),
            ),
        )
        resolved_gender = resolve_word_gender(
            display_word,
            explicit_gender=explicit_gender,
            space=self._space,
        )
        if resolved_gender == "unknown":
            resolved_gender = resolve_word_gender(
                base_word,
                explicit_gender=explicit_gender,
                space=self._space,
            )
        _publish_nickname_brief(
            ctx,
            modifier_id=self.id,
            raw_word=display_word,
            echo_instruction="предложение и при желании мягко перекликнись с ним в тексте",
            summary_prefix="прозвище",
            gender=resolved_gender,
        )


class SavedPlacesModifier:
    """Loads DB-backed `saved_places` and publishes them into `GEO_TARGETS`."""

    @property
    def id(self) -> str:
        return "saved_places"

    @property
    def title_ru(self) -> str:
        return "Мои города"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS,)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    @property
    def auto_provide(self) -> bool:
        return True

    async def run(self, ctx: PipelineContext) -> None:
        async with ctx.session_factory() as session:
            repo = SunshineRepository(session)
            places = await repo.list_places()
        for place in places:
            ctx.bus.publish(
                GEO_TARGETS,
                GeoTarget(
                    label=place.name,
                    lat=place.lat,
                    lon=place.lon,
                    query_city=place.query_city,
                    role="current" if place.is_current else "saved",
                    source_modifier=self.id,
                ),
            )


class NotesModifier:
    """Loads active upcoming reminders from PostgreSQL and publishes a `ComposerBrief`."""

    @property
    def id(self) -> str:
        return "notes"

    @property
    def title_ru(self) -> str:
        return "Заметки"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS,)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        async with ctx.session_factory() as session:
            repo = SunshineRepository(session)
            notes = await repo.list_relevant_notes(
                ref_date=ctx.local_today,
                horizon_days=2,
                now_local_time=ctx.reference_local_dt.time(),
            )
        if not notes:
            return
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Активные заметки и напоминания",
                body=f"{_NOTES_GUIDANCE}\n\n{_format_notes_brief(notes)}",
                summary_label=f"заметки ({len(notes)})",
                priority=_PRIORITY_NOTES,
            ),
        )


class WeatherModifier:
    """Consumes `GEO_TARGETS` and publishes equal weather telemetry into `COMPOSER_BRIEFS`."""

    def __init__(
        self,
        *,
        forecast_tomorrow: bool,
        weather_client: OpenWeatherClient,
        geo_client: GeoTelemetryClient | None = None,
        climate_client: ClimateAnomalyClient | None = None,
    ) -> None:
        self._forecast_tomorrow = forecast_tomorrow
        self._weather = weather_client
        self._geo = geo_client
        self._climate = climate_client

    @property
    def id(self) -> str:
        return "weather_tomorrow" if self._forecast_tomorrow else "weather_today"

    @property
    def title_ru(self) -> str:
        return "Погода на завтра" if self._forecast_tomorrow else "Погода сегодня"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (WEATHER_REPORTS, COMPOSER_BRIEFS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS,)

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        targets = ctx.bus.get(GEO_TARGETS)
        if not targets:
            return

        weather_ctx = await collect_unified_weather_context(
            targets=targets,
            forecast_tomorrow=self._forecast_tomorrow,
            local_today=ctx.local_today,
            weather_client=self._weather,
            geo_client=self._geo,
            climate_client=self._climate,
        )
        climate_ok, total_cities, detail = weather_ctx.describe_for_trace()
        if total_cities > 0:
            dedup_labels = ", ".join(city.report.label for city in weather_ctx.all_cities)
            await ctx.report_progress(f"Телеметрия ({total_cities}): {dedup_labels}")
            await ctx.report_progress(f"Клим. норма ({climate_ok}/{total_cities}): {detail}")

        reports = tuple(city.report for city in weather_ctx.all_cities)
        for report in reports:
            ctx.bus.publish(WEATHER_REPORTS, report)

        prompt_lines = weather_ctx.format_prompt_lines()
        if prompt_lines:
            horizon = "Прогноз погоды на завтра" if self._forecast_tomorrow else "Погода на сегодня"
            ctx.bus.publish(
                COMPOSER_BRIEFS,
                ComposerBrief(
                    modifier_id=self.id,
                    heading=horizon,
                    body=_WEATHER_GUIDANCE + "\n" + "\n".join(prompt_lines),
                    summary_label=f"{self.title_ru} ({total_cities})",
                    priority=_PRIORITY_WEATHER,
                ),
            )
