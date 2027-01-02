"""Adaptive semantic nickname DAG modifier (`nickname`).

Responsibility:
    Implements `NicknameModifier` plus its deterministic helpers (`pick_weighted_favorite`,
    `build_sampler_state`) backed strictly by `daily_digests` + `digest_features` (SSOT
    for ratings) and `word_overrides` (`favorite` / `blocked` personal dictionary).

Invariants:
    - Strictly implements `ModifierAdapter[PipelineContext]` with zero hidden flags.
    - Uses the single universal `feedback_multiplier` for weighted favorite selection.
    - Dry-run mode never consumes Redis pins or writes shortlist logs.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    secrets, collections.abc, dataclasses, datetime, types, typing, pydantic,
    bot_core.application.*, bot_core.domain.*, bot_core.infrastructure.*.

Extension Point:
    Adjust shortlist exploration or gender-agreement rules here.
"""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, Field

from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    NICKNAME_SELECTIONS,
    ComposerBrief,
    NicknameSelection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.subagent import SubagentSpec, SubagentTool
from bot_core.application.word_overrides import KNOWN_WORD_GENDERS, resolve_word_gender
from bot_core.domain.formatting import JsonValue
from bot_core.domain.sunshine import (
    DigestReaction,
    WordOverride,
    WordOverrideStatus,
    feedback_multiplier,
)
from bot_core.infrastructure.clients.llm import ToolSchema
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    NicknameSpaceStore,
    ReactionRecord,
    SamplerError,
    SamplerState,
    make_sampler_config,
    sample_blind_shortlist,
)

_PRIORITY_NICKNAME: Final[int] = 1
_SHORTLIST_COOLDOWN_DAYS: Final[int] = 3
_MAX_SHORTLIST_CALLS: Final[int] = 4
_NICKNAME_PROMPT_NAME: Final[str] = "subagent_nickname"
_GET_NICKNAME_TOOL_NAME: Final[str] = "get_nickname_candidates"
_REACTION_UNIT_WEIGHT: Final[float] = 1.0
_WEIGHT_SCALE: Final[int] = 1000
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


@dataclass(frozen=True)
class FavoriteWordCandidate:
    """Candidate nickname in the daytime reuse pool weighted by universal `feedback_multiplier`."""

    lemma: str
    word: str
    gender: str
    multiplier: float


def pick_weighted_favorite(
    favorites: Sequence[FavoriteWordCandidate],
    *,
    exclude_lemma: str | None = None,
) -> FavoriteWordCandidate:
    """Samples one favorite nickname weighted by universal `feedback_multiplier`."""
    pool = (
        [item for item in favorites if item.lemma != exclude_lemma]
        if len(favorites) > 1 and exclude_lemma is not None
        else list(favorites)
    )
    active = pool if pool else list(favorites)
    tickets = [max(1, round(item.multiplier * _WEIGHT_SCALE)) for item in active]
    ticket = secrets.randbelow(sum(tickets))
    acc = 0
    for item, weight in zip(active, tickets, strict=True):
        acc += weight
        if ticket < acc:
            return item
    return active[-1]


def build_sampler_state(
    *,
    digest_nicknames: Sequence[tuple[str, int | None, datetime]],
    cooldown_words: set[str],
    space: NicknameSpace,
    now_utc: datetime,
    word_overrides: Sequence[WordOverride] = (),
) -> SamplerState:
    """Builds `SamplerState` from `word_overrides` (`favorite`/`blocked`) and `daily_digests`."""
    shown_indices: list[int] = []
    shown_ages: list[float] = []
    likes: list[ReactionRecord] = []
    dislikes: list[ReactionRecord] = []
    custom_indices: set[int] = set()

    for record in word_overrides:
        idx = space.word_to_index.get(record.lemma)
        if idx is None or idx in custom_indices:
            continue
        custom_indices.add(idx)
        updated = record.updated_at
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        age_days = max(0.0, (now_utc - updated).total_seconds() / 86400.0)
        if record.status == WordOverrideStatus.FAVORITE.value:
            likes.append(
                ReactionRecord(word_index=idx, weight=_REACTION_UNIT_WEIGHT, age_days=age_days)
            )
        elif record.status == WordOverrideStatus.BLOCKED.value:
            dislikes.append(
                ReactionRecord(word_index=idx, weight=_REACTION_UNIT_WEIGHT, age_days=age_days)
            )

    for word_lemma, reaction, created_at in digest_nicknames:
        idx = space.word_to_index.get(word_lemma)
        if idx is None:
            continue
        created = created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        age_days = max(0.0, (now_utc - created).total_seconds() / 86400.0)
        shown_indices.append(idx)
        shown_ages.append(age_days)
        if idx in custom_indices:
            continue
        if reaction == int(DigestReaction.LIKE):
            likes.append(
                ReactionRecord(word_index=idx, weight=_REACTION_UNIT_WEIGHT, age_days=age_days)
            )
        elif reaction == int(DigestReaction.MEH):
            dislikes.append(
                ReactionRecord(word_index=idx, weight=_REACTION_UNIT_WEIGHT, age_days=age_days)
            )

    blocked_indices = {
        space.word_to_index[cw.lemma]
        for cw in word_overrides
        if cw.status == WordOverrideStatus.BLOCKED.value and cw.lemma in space.word_to_index
    }
    cooldown_indices = {
        space.word_to_index[word] for word in cooldown_words if word in space.word_to_index
    }
    return SamplerState(
        shown_indices=tuple(shown_indices),
        shown_age_days=tuple(shown_ages),
        likes=tuple(likes),
        dislikes=tuple(dislikes),
        session_excluded=frozenset(cooldown_indices | blocked_indices),
    )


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
                "Вплети само это обращение обычным шрифтом со строчной буквы "
                "(без жирного выделения <b>), при этом само первое предложение приветствия "
                "начинай как обычно с заглавной буквы; "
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
        custom_record = await SunshineRepository(session).get_word_override(pinned_word)
        if custom_record is not None and custom_record.gender in KNOWN_WORD_GENDERS:
            db_gender = custom_record.gender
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
        """Handles follow-up daily digests via liked today's word or unified favorite pool."""
        if ctx.is_dry_run and ctx.slot_id == "plan_1":
            return False
        primary_today = await repo.get_today_primary_nickname(
            start_utc=day_start_utc,
            end_utc=day_end_utc,
        )
        if primary_today is None:
            return False

        primary_word, primary_display, primary_rx = primary_today
        all_custom = await repo.list_word_overrides()
        custom_by_lemma = {item.lemma: item for item in all_custom}
        blocked_lemmas = {
            item.lemma for item in all_custom if item.status == WordOverrideStatus.BLOCKED.value
        }

        primary_custom = custom_by_lemma.get(primary_word)
        primary_is_favorite = (
            primary_custom is not None
            and primary_custom.status == WordOverrideStatus.FAVORITE.value
        )
        if primary_word not in blocked_lemmas and (
            primary_rx == int(DigestReaction.LIKE) or primary_is_favorite
        ):
            explicit_gender = (
                primary_custom.gender
                if primary_custom is not None and primary_custom.gender in KNOWN_WORD_GENDERS
                else None
            )
            self._publish_selected(
                ctx,
                base_word=primary_word,
                display_word=primary_display,
                word_source="today_liked",
                explicit_gender=explicit_gender,
            )
            return True

        rated_pairs = await repo.list_rated_digest_words()
        reactions_by_lemma: dict[str, list[int]] = {}
        liked_digest_lemmas: set[str] = set()
        for lemma, rx in rated_pairs:
            reactions_by_lemma.setdefault(lemma, []).append(rx)
            if rx == int(DigestReaction.LIKE):
                liked_digest_lemmas.add(lemma)

        candidates: list[FavoriteWordCandidate] = []
        seen_lemmas: set[str] = set()
        for cw in all_custom:
            if cw.status != WordOverrideStatus.FAVORITE.value:
                continue
            seen_lemmas.add(cw.lemma)
            candidates.append(
                FavoriteWordCandidate(
                    lemma=cw.lemma,
                    word=cw.word.strip().lower(),
                    gender=cw.gender,
                    multiplier=feedback_multiplier(reactions_by_lemma.get(cw.lemma, ())),
                )
            )
        for lemma in sorted(liked_digest_lemmas):
            if lemma in seen_lemmas or lemma in blocked_lemmas:
                continue
            candidates.append(
                FavoriteWordCandidate(
                    lemma=lemma,
                    word=lemma,
                    gender="unknown",
                    multiplier=feedback_multiplier(reactions_by_lemma.get(lemma, ())),
                )
            )

        if not candidates:
            return False
        last_word = await repo.get_last_digest_word()
        chosen = pick_weighted_favorite(candidates, exclude_lemma=last_word)
        explicit_gender = chosen.gender if chosen.gender in KNOWN_WORD_GENDERS else None
        self._publish_selected(
            ctx,
            base_word=chosen.lemma,
            display_word=chosen.word,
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
        day_end_utc = (
            datetime.combine(local_today, time(0, 0), tzinfo=local_tz) + timedelta(days=1)
        ).astimezone(UTC)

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
            digest_nicknames = await repo.list_digest_nicknames_since(since_utc)
            cooldown_words = await repo.get_recent_shortlist_words(
                ref_date=local_today,
                cooldown_days=_SHORTLIST_COOLDOWN_DAYS,
            )
            all_word_overrides = await repo.list_word_overrides()

        base_state = build_sampler_state(
            digest_nicknames=digest_nicknames,
            cooldown_words=cooldown_words,
            space=self._space,
            now_utc=now_utc,
            word_overrides=all_word_overrides,
        )
        selection = await self._run_nickname_subagent(ctx, base_state)
        ctx.bus.publish(NICKNAME_SELECTIONS, selection)
        resolved_gender = resolve_word_gender(selection.display_word, space=self._space)
        if resolved_gender == "unknown":
            resolved_gender = resolve_word_gender(selection.base_word, space=self._space)
        _publish_nickname_brief(
            ctx,
            modifier_id=self.id,
            raw_word=selection.display_word,
            echo_instruction="предложение и один раз естественно перекликнись с ним в тексте",
            summary_prefix="прозвище",
            gender=resolved_gender,
        )

    async def _run_nickname_subagent(
        self,
        ctx: PipelineContext,
        base_state: SamplerState,
    ) -> NicknameSelection:
        """Runs the blind shortlist subagent and returns the validated NicknameSelection."""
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
        return NicknameSelection(
            base_word=base_word,
            display_word=display_word,
            word_source=offered_sources[base_word],
            offered_words=tuple(sorted(already_offered)),
            batches=tuple(batches),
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
