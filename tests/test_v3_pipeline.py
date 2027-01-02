"""Combat-grade unit tests for v3.0 unified Modifier DAG, Rich Messages, SubagentRunner, and Test Checklist UI."""

from __future__ import annotations

import importlib.util
import io
import itertools
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import fakeredis.aioredis
import httpx
import numpy as np
import pytest
from aiogram.types import (
    InputRichBlockDetails,
    InputRichBlockDivider,
    InputRichBlockMap,
    InputRichBlockParagraph,
    InputRichBlockPhoto,
    InputRichBlockSlideshow,
    RichTextBold,
    RichTextItalic,
    RichTextSpoiler,
    RichTextUrl,
)
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from bot_core.application.daily_planner import (
    DailyPlanStore,
    build_daily_plan,
    effective_probability,
)
from bot_core.application.digest_service import (
    DigestGenerationError,
    DigestService,
    build_composer_tools,
    validate_submitted_digest,
)
from bot_core.application.digest_trace import (
    DigestTraceRecorder,
    ProgressCallback,
    format_admin_trace_html,
)
from bot_core.application.note_service import NotePastTimeError, create_structured_note
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.pipeline import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    HISTORY_TAGS,
    MEDIA_ASSETS,
    RICH_SECTIONS,
    WEATHER_REPORTS,
    ArtifactBus,
    ArtifactKey,
    ArtifactPayload,
    ArtifactTypeError,
    ComposedBlock,
    ComposedDigest,
    DagCycleError,
    DigestHistory,
    GeoTarget,
    MediaAsset,
    ModifierDescriptor,
    ModifierRegistry,
    PipelineContext,
    RichSection,
    SubagentError,
    SubagentRunner,
    SubagentSpec,
    SubagentTool,
    build_details_block,
    build_digest_history,
    build_map_block,
    build_photo_or_slideshow_block,
    build_recipe_features,
    build_rich_digest,
    html_to_rich_text,
    render_composed_digest_html,
    resolve_dag_layers,
    run_modifier_dag,
)
from bot_core.application.pipeline.artifacts import NICKNAME_SELECTIONS, HistoryTag
from bot_core.application.pipeline.modifiers import (
    EarthNewsModifier,
    FavoriteWordCandidate,
    ImmichMemoryModifier,
    MuseumObjectModifier,
    NicknameModifier,
    NotesModifier,
    ThisDayInHistoryModifier,
    WeatherModifier,
    WorldCityModifier,
    build_sampler_state,
    format_place_from_levels,
    pick_weighted_favorite,
)
from bot_core.application.pipeline.photo_selection import (
    compute_dhash,
    deduplicate_by_dhash_async,
    hamming_distance,
    select_spread_day_candidates,
)
from bot_core.application.pipeline.subagent_tools import (
    EarthScienceSubagentOutput,
    HistorySubagentOutput,
    ImmichMemorySubagentOutput,
    MuseumObjectSubagentOutput,
    PhotoCaption,
    WorldCitySubagentOutput,
    make_searxng_search_tool,
)
from bot_core.application.word_overrides import infer_russian_gender, resolve_word_gender
from bot_core.config.settings import (
    DigestModifierPolicy,
    DigestSettings,
    ModifierPlacement,
    Settings,
)
from bot_core.domain.enums import UserRole
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue
from bot_core.domain.models import User
from bot_core.domain.sunshine import (
    DigestReaction,
    WordOverride,
    WordOverrideStatus,
    feedback_multiplier,
    feedback_score,
)
from bot_core.infrastructure.clients.embedder import EmbedderClient
from bot_core.infrastructure.clients.geo import WorldCity, WorldCityCatalog
from bot_core.infrastructure.clients.immich import ImmichAsset, ImmichClient
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmResponse,
    LlmToolCall,
    OpenWebUiClient,
    ToolSchema,
    make_user_message,
)
from bot_core.infrastructure.clients.museum import (
    CommonsMediaItem,
    MuseumClient,
    MuseumDiscovery,
    _is_clean_subcategory,
    pick_balanced_root,
    pick_weighted_category,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel
from bot_core.infrastructure.clients.openalex import (
    OpenAlexClient,
    OpenAlexPaper,
    normalize_doi,
    reconstruct_abstract,
)
from bot_core.infrastructure.clients.openweather import OpenWeatherClient, WeatherSnapshot
from bot_core.infrastructure.clients.searxng import SearchSnippet, SearxngClient
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    GENDER_LABELS,
    NicknameSpace,
    NicknameSpaceStore,
    SamplerError,
    append_words_to_space_file,
    format_embedding_prompts,
    load_nickname_space,
    project_raw_embeddings,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.callbacks import DigestReactCb
from bot_core.presentation.callbacks import TestBuilderCb as BuilderCb
from bot_core.presentation.filters import IsAdminFilter
from bot_core.presentation.handlers.admin import router as admin_panel_router
from bot_core.presentation.handlers.sunshine import admin_router as sunshine_admin_router
from bot_core.presentation.handlers.sunshine import (
    cb_test_builder_random,
    cb_test_builder_run,
    cb_test_builder_toggle,
)
from bot_core.presentation.handlers.sunshine.reactions import cb_digest_reaction
from bot_core.presentation.keyboards.sunshine_kb import digest_reaction_kb, post_reaction_kb
from bot_core.presentation.keyboards.sunshine_kb import test_builder_kb as make_builder_kb
from bot_core.presentation.messaging.screen_manager import Responder


@dataclass(frozen=True)
class _DummyPayload(ArtifactPayload):
    value: str


_CHAN_A: Final[ArtifactKey[_DummyPayload]] = ArtifactKey("chan_a", _DummyPayload)
_CHAN_B: Final[ArtifactKey[_DummyPayload]] = ArtifactKey("chan_b", _DummyPayload)


class _ProducerMod:
    def __init__(self, mod_id: str, produces: tuple[ArtifactKey[ArtifactPayload], ...], consumes: tuple[ArtifactKey[ArtifactPayload], ...], log: list[str], *, fail: bool = False) -> None:
        self._id = mod_id
        self._produces = produces
        self._consumes = consumes
        self._log = log
        self._fail = fail

    @property
    def id(self) -> str:
        return self._id

    @property
    def title_ru(self) -> str:
        return self._id

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return self._produces

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return self._consumes

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        self._log.append(self._id)
        if self._fail:
            msg = f"boom in {self._id}"
            raise BotCoreError(msg)
        if _CHAN_A in self._produces:
            ctx.bus.publish(_CHAN_A, _DummyPayload(self._id))
        if _CHAN_B in self._produces:
            seen = [item.value for item in ctx.bus.get(_CHAN_A)]
            ctx.bus.publish(_CHAN_B, _DummyPayload(",".join(seen)))


def _make_pipeline_ctx() -> PipelineContext:
    return PipelineContext(
        slot_id="morning",
        slot_label="Утренний",
        reference_local_dt=datetime(2026, 12, 21, 9, 0),
        bus=ArtifactBus(),
        subagent=MagicMock(spec=SubagentRunner),
        history=build_digest_history(()),
        session_factory=MagicMock(),
    )


def test_artifact_bus_enforces_runtime_type_safety() -> None:
    """ArtifactBus stores typed tuples and raises ArtifactTypeError on mismatched payloads."""
    bus = ArtifactBus()
    bus.publish(_CHAN_A, _DummyPayload("ok"))
    assert bus.get(_CHAN_A) == (_DummyPayload("ok"),)
    assert bus.get(_CHAN_B) == ()

    raw_key: ArtifactKey[ArtifactPayload] = _CHAN_A
    with pytest.raises(ArtifactTypeError):
        bus.publish(
            raw_key,
            GeoTarget("X", 1.0, 2.0, None, role="saved", source_modifier="m"),
        )


@pytest.mark.asyncio
async def test_dag_resolves_topological_layers_detects_cycles_and_isolates_failures() -> None:
    """Kahn DAG runs producers before consumers, rejects cycles, and isolates failing adapters."""
    log: list[str] = []
    p1 = _ProducerMod("p1", (_CHAN_A,), (), log)
    p2 = _ProducerMod("p2", (_CHAN_A,), (), log, fail=True)
    consumer = _ProducerMod("c1", (_CHAN_B,), (_CHAN_A,), log)

    layers = resolve_dag_layers((consumer, p1, p2))
    assert len(layers) == 2
    assert {m.id for m in layers[0]} == {"p1", "p2"}
    assert [m.id for m in layers[1]] == ["c1"]

    ctx = _make_pipeline_ctx()
    report = await run_modifier_dag((consumer, p1, p2), ctx)
    assert "p1" in report.succeeded_ids
    assert "c1" in report.succeeded_ids
    assert report.failed_ids == ("p2",)
    assert ctx.bus.get(_CHAN_B) == (_DummyPayload("p1"),)

    # Cycle detection
    cyc_a = _ProducerMod("ca", (_CHAN_A,), (_CHAN_B,), log)
    cyc_b = _ProducerMod("cb", (_CHAN_B,), (_CHAN_A,), log)
    with pytest.raises(DagCycleError):
        resolve_dag_layers((cyc_a, cyc_b))


def test_rich_builder_converts_html_expands_inline_sections_and_builds_all_block_types() -> None:
    """build_rich_digest converts inline HTML, expands [[section:<id>]], and supports all Rich blocks."""
    parsed = html_to_rich_text(
        'Привет, <b>солнце</b>! <i>Ссылка</i>: <a href="https://doi.org/10.1000/xyz">DOI</a> '
        "<tg-spoiler>секрет</tg-spoiler>"
    )
    assert isinstance(parsed, list)
    assert any(isinstance(node, RichTextBold) for node in parsed)
    assert any(isinstance(node, RichTextItalic) for node in parsed)
    assert any(isinstance(node, RichTextUrl) for node in parsed)
    assert any(isinstance(node, RichTextSpoiler) for node in parsed)

    map_block = build_map_block(lat=64.15, lon=-21.94, caption="Рейкьявик", zoom=10)
    assert isinstance(map_block, InputRichBlockMap)

    single_photo = build_photo_or_slideshow_block(
        (MediaAsset("a1", b"\xff\xd8\xffJPEG1", "Кадр 1", "a1.jpg", "immich_memory"),)
    )
    assert isinstance(single_photo, InputRichBlockPhoto)

    carousel = build_photo_or_slideshow_block(
        (
            MediaAsset("a1", b"\xff\xd8\xffJPEG1", "Кадр 1", "a1.jpg", "immich_memory"),
            MediaAsset("a2", b"\xff\xd8\xffJPEG2", "Кадр 2", "a2.jpg", "immich_memory"),
        ),
        slideshow_caption="14.09.2025 · 13:15–22:40 · Москва",
    )
    assert isinstance(carousel, InputRichBlockSlideshow)
    assert carousel.caption is not None
    assert carousel.caption.text == "14.09.2025 · 13:15–22:40 · Москва"

    details = build_details_block(
        summary="Подробнее о статье",
        paragraphs=("Методы: спутниковая альтиметрия.", "Вывод: ускорение таяния на 12%."),
    )
    assert isinstance(details, InputRichBlockDetails)

    sections = (
        RichSection(section_id="immich_memory", title="Фото", blocks=(carousel,)),
        RichSection(section_id="world_city", title="Точка на карте", blocks=(map_block,)),
        RichSection(section_id="unplaced_details", title="Подробнее", blocks=(details,)),
    )
    composed = ComposedDigest(
        greeting="<b>Доброе утро!</b>",
        blocks=(
            ComposedBlock(text="В другом городе сегодня прохладно."),
            ComposedBlock(text="Вспоминал нашу прогулку.", section_id="immich_memory"),
            ComposedBlock(text="А теперь перенесёмся в Рейкьявик.", section_id="world_city"),
        ),
        closing="Обнимаю крепко.",
    )
    rich_msg = build_rich_digest(composed, sections)
    assert rich_msg.blocks is not None
    block_types = [type(b) for b in rich_msg.blocks]
    # Greeting + blocks[0] share the first paragraph with a blank line (no divider),
    # each subsequent block is separated by strictly one Divider, unplaced sections
    # are appended after a Divider, and closing is emitted without a preceding Divider.
    assert block_types == [
        InputRichBlockParagraph,
        InputRichBlockDivider,
        InputRichBlockParagraph,
        InputRichBlockSlideshow,
        InputRichBlockDivider,
        InputRichBlockParagraph,
        InputRichBlockMap,
        InputRichBlockDivider,
        InputRichBlockDetails,
        InputRichBlockParagraph,
    ]
    # Verify closing merges with a blank line (no divider) when the last block has no section_id.
    composed_text_only = ComposedDigest(
        greeting="Привет!",
        blocks=(
            ComposedBlock(text="Сегодня тепло."),
            ComposedBlock(text="Не забудь про планы."),
        ),
        closing="Обнимаю.",
    )
    rich_text_only = build_rich_digest(composed_text_only, ())
    assert rich_text_only.blocks is not None
    assert [type(b) for b in rich_text_only.blocks] == [
        InputRichBlockParagraph,
        InputRichBlockDivider,
        InputRichBlockParagraph,
    ]
    plain = render_composed_digest_html(composed)
    assert "Доброе утро!" in plain
    assert "Рейкьявик" in plain
    assert "Обнимаю крепко." in plain


class _SampleSubagentOutput(BaseModel):
    headline: str = Field(min_length=3)
    score: int = Field(ge=1, le=10)


@pytest.mark.asyncio
async def test_subagent_runner_executes_tools_retries_invalid_submit_and_validates(
    tmp_path: Path,
) -> None:
    """SubagentRunner runs custom tools, self-corrects invalid Pydantic submits, and returns typed output."""
    prompts_dir = tmp_path / "sub_prompts"
    prompts_dir.mkdir()
    (prompts_dir / "demo_sub.md").write_text("You are a test subagent.", encoding="utf-8")

    step = {"n": 0}

    async def fake_complete(
        messages: list[ChatMessage],
        *,
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = (messages, tools)
        step["n"] += 1
        if step["n"] == 1:
            return LlmResponse(
                content="",
                tool_calls=(LlmToolCall("t1", "lookup", {"q": "mars"}, '{"q":"mars"}'),),
                finish_reason="tool_calls",
            )
        if step["n"] == 2:
            # Invalid score=99 -> Pydantic validation should bounce back to LLM
            return LlmResponse(
                content="",
                tool_calls=(
                    LlmToolCall("t2", "submit_result", {"headline": "Mars", "score": 99}, "{}"),
                ),
                finish_reason="tool_calls",
            )
        return LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall("t3", "submit_result", {"headline": "Mars Ice", "score": 9}, "{}"),
            ),
            finish_reason="tool_calls",
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    runner = SubagentRunner(llm_client=mock_llm, prompt_loader=PromptLoader(prompts_dir))

    async def fake_lookup(args: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {"found": f"info about {args.get('q')}"}

    spec = SubagentSpec(
        name="demo",
        prompt_name="demo_sub",
        output_schema=_SampleSubagentOutput,
        tools=(
            SubagentTool(
                name="lookup",
                schema={
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Lookup info",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    },
                },
                handler=fake_lookup,
            ),
        ),
        max_steps=5,
    )
    out = await runner.run(spec, user_prompt="Research Mars")
    assert out == _SampleSubagentOutput(headline="Mars Ice", score=9)

    # Exhausting max_steps raises SubagentError
    mock_llm.complete = AsyncMock(
        return_value=LlmResponse(content="still thinking", tool_calls=(), finish_reason="stop")
    )
    with pytest.raises(SubagentError):
        await runner.run(spec, user_prompt="Will fail")


def test_history_metadata_roundtrip_and_digest_slot_validation() -> None:
    """build_digest_features + build_digest_history roundtrip cleanly; invalid slot bounds fail."""
    feats = build_recipe_features(
        modifier_ids=("saved_places", "world_city"),
        history_tags=(
            HistoryTag(modifier_id="world_city", key="world_city_country", value="IS"),
            HistoryTag(modifier_id="immich_memory", key="immich_asset_id", value="img-42"),
        ),
    )
    hist: DigestHistory = build_digest_history([(1, m, k, v, None) for m, k, v in feats])
    assert hist.recent_modifier_sets == (frozenset({"saved_places", "world_city"}),)
    assert hist.values_for("world_city_country") == frozenset({"IS"})
    assert hist.values_for("immich_asset_id") == frozenset({"img-42"})

    with pytest.raises(ValidationError, match="cannot fit"):
        DigestSettings(
            window="09:00-10:00",
            daily_count="3-5",
            min_gap_minutes=60,
            modifiers_per_message="1-2",
            modifiers={"nickname": DigestModifierPolicy(placement=ModifierPlacement.FIRST, required=True)},
            space_path="data/space.npz",
            taste_count=15,
            explore_count=15,
            history_context_days=14,
        )


@pytest.mark.asyncio
async def test_test_builder_checklist_toggle_empty_guard_and_random(
    test_lexicon: LexiconRegistry,
) -> None:
    """Test checklist keyboard renders checkboxes dynamically and FSM toggle/run/random handlers work."""
    l10n = test_lexicon.get("ru")
    descriptors = (
        ModifierDescriptor(id="saved_places", title_ru="Мои города"),
        ModifierDescriptor(id="world_city", title_ru="Точка мира"),
    )
    kb = make_builder_kb(
        l10n,
        descriptors=descriptors,
        selected_ids=frozenset({"saved_places"}),
    )
    all_texts = [btn.text for row in kb.inline_keyboard for btn in row]
    assert "✅ Мои города" in all_texts
    assert "⬜ Точка мира" in all_texts
    assert l10n.sunshine.btn_test_builder_run in all_texts
    assert l10n.sunshine.btn_test_builder_random in all_texts

    # Verify duplicate registration fails fast in ModifierRegistry
    log: list[str] = []
    reg = ModifierRegistry([_ProducerMod("dup_m", (COMPOSER_BRIEFS,), (), log)])
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register(_ProducerMod("dup_m", (COMPOSER_BRIEFS,), (), log))

    # FSM toggle -> uncheck saved_places -> empty run shows error banner without calling generate_test_digest
    fsm_store: dict[str, list[str]] = {"test_builder_selected": ["saved_places"]}
    state = MagicMock()
    state.get_data = AsyncMock(side_effect=lambda: dict(fsm_store))
    state.update_data = AsyncMock(side_effect=fsm_store.update)

    admin_user = MagicMock(telegram_id=777, is_admin=True)
    responder = MagicMock()
    responder.l10n = l10n
    responder.show_screen = AsyncMock()
    responder.send_to = AsyncMock(return_value=None)

    digest_service = MagicMock(spec=DigestService)
    digest_service.registered_modifiers.return_value = descriptors
    digest_service.default_test_modifier_ids.return_value = ("saved_places",)
    digest_service.pick_random_test_modifier_ids.return_value = ("saved_places", "world_city")
    digest_service.generate_test_digest = AsyncMock()

    await cb_test_builder_toggle(
        MagicMock(),
        BuilderCb(action="toggle", value="saved_places"),
        state,
        digest_service=digest_service,
        responder=responder,
    )
    assert fsm_store["test_builder_selected"] == []

    await cb_test_builder_run(
        MagicMock(),
        state,
        user=admin_user,
        digest_service=digest_service,
        responder=responder,
    )
    digest_service.generate_test_digest.assert_not_awaited()
    assert l10n.sunshine.test_builder_empty_error in responder.show_screen.await_args.args[0]

    # Random action saves random selection and invokes generate_test_digest
    digest_service.generate_test_digest = AsyncMock(
        return_value=MagicMock(
            slot_label="Тестовый конструктор",
            base_word="компас",
            display_word="компас",
            word_source="explore",
            trace=MagicMock(elapsed_sec=1, steps=(), shortlist_batches=(), llm_calls=2),
            slot_time_label="09:00",
        )
    )
    await cb_test_builder_random(
        MagicMock(),
        state,
        user=admin_user,
        digest_service=digest_service,
        responder=responder,
    )
    assert fsm_store["test_builder_selected"] == ["saved_places", "world_city"]
    digest_service.generate_test_digest.assert_awaited_once()


# --- Commit 33: OpenAlex, dHash multi-photo selection, subagent-backed modifiers ---


@pytest.mark.asyncio
async def test_openalex_client_normalizes_doi_reconstructs_abstract_and_parses_works() -> None:
    """OpenAlexClient normalizes DOI prefixes, reconstructs inverted abstracts, and fetches works offline."""
    assert normalize_doi("https://doi.org/10.1038/s41561-026-00010-1") == "10.1038/s41561-026-00010-1"
    assert normalize_doi("DOI: 10.1126/science.abc1234.") == "10.1126/science.abc1234"

    inv = {"Glaciers": [0], "melt": [1], "faster": [2], "in": [3], "summer.": [4]}
    assert reconstruct_abstract(inv) == "Glaciers melt faster in summer."
    assert reconstruct_abstract(None) == ""

    sample_work = {
        "id": "https://openalex.org/W4200000001",
        "doi": "https://doi.org/10.1038/s41561-026-00010-1",
        "title": "Accelerated glacier thinning across High Mountain Asia",
        "publication_date": "2026-10-15",
        "cited_by_count": 28,
        "primary_location": {"source": {"display_name": "Nature Geoscience"}},
        "authorships": [
            {"author": {"display_name": "E. Ivanova"}},
            {"author": {"display_name": "M. Chen"}},
        ],
        "open_access": {"oa_url": "https://example.org/paper.pdf"},
        "abstract_inverted_index": inv,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works":
            return httpx.Response(200, json={"results": [sample_work]})
        if request.url.path.startswith("/works/https://doi.org/"):
            return httpx.Response(200, json=sample_work)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAlexClient(http_client=http_client)
        papers = await client.search_papers(
            query="glacier thinning",
            from_publication_date=date(2026, 1, 1),
        )
        assert len(papers) == 1
        assert papers[0].doi == "10.1038/s41561-026-00010-1"
        assert papers[0].doi_url == "https://doi.org/10.1038/s41561-026-00010-1"
        assert papers[0].journal == "Nature Geoscience"
        assert papers[0].abstract == "Glaciers melt faster in summer."

        fetched = await client.fetch_paper_by_doi("10.1038/s41561-026-00010-1")
        assert fetched is not None
        assert fetched.openalex_id == "https://openalex.org/W4200000001"


def _make_synthetic_jpeg(kind: str) -> bytes:
    """Generates a deterministic 64x64 JPEG with distinct visual structure for dHash tests."""
    img = Image.new("RGB", (64, 64))
    px = img.load()
    assert px is not None
    for y in range(64):
        for x in range(64):
            if kind == "h_grad":
                val = x * 4
                px[x, y] = (val, val, val)
            elif kind == "h_grad_near":
                val = min(255, x * 4 + 2)
                px[x, y] = (val, val, val)
            elif kind == "h_rev":
                val = 255 - x * 4
                px[x, y] = (val, val, val)
            else:
                val = 250 if ((x // 8) + (y // 8)) % 2 == 0 else 10
                px[x, y] = (val, val, val)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_photo_selection_spreads_day_and_deduplicates_visually_similar_dhash() -> None:
    """dHash deduplication drops near-duplicate burst frames and preserves visually distinct shots."""
    jpg_a = _make_synthetic_jpeg("h_grad")
    jpg_a_dup = _make_synthetic_jpeg("h_grad_near")
    jpg_b = _make_synthetic_jpeg("h_rev")
    jpg_c = _make_synthetic_jpeg("checker")

    h_a = compute_dhash(jpg_a)
    h_dup = compute_dhash(jpg_a_dup)
    h_b = compute_dhash(jpg_b)
    h_c = compute_dhash(jpg_c)
    assert hamming_distance(h_a, h_dup) < 10
    assert hamming_distance(h_a, h_b) >= 10
    assert hamming_distance(h_a, h_c) >= 10

    day = date(2026, 7, 14)
    assets = tuple(
        ImmichAsset(f"a{i}", day, datetime(2026, 7, 14, 9 + i, 0), 55.7, 37.6, "", "", "")
        for i in range(10)
    )
    spread = select_spread_day_candidates(assets, max_candidates=4)
    assert len(spread) == 4
    assert spread[0].asset_id == "a0"
    assert spread[-1].asset_id == "a9"

    deduped = await deduplicate_by_dhash_async(
        [(assets[0], jpg_a), (assets[1], jpg_a_dup), (assets[2], jpg_b), (assets[3], jpg_c)],
        max_selected=3,
        min_hamming=10,
    )
    assert [pair[0].asset_id for pair in deduped] == ["a0", "a2", "a3"]


@pytest.mark.asyncio
async def test_weather_modifier_publishes_zero_rich_sections(db_manager: DatabaseManager) -> None:
    """WeatherModifier feeds prose brief + WEATHER_REPORTS without emitting a raw weather_table."""
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(
        return_value=WeatherSnapshot(
            label="МГУ",
            city_name="Москва",
            temp_c=-2,
            feels_like_c=-6,
            description="снег",
            wind_speed_ms=4,
            wind_advice_key="moderate",
            humidity_pct=82,
            pressure_hpa=1012,
            sunrise_utc=None,
            sunset_utc=None,
            daylight_hm="7 ч 00 мин",
            lat=55.70,
            lon=37.53,
        )
    )
    mock_weather.get_air_quality = AsyncMock(return_value="1/5")

    ctx = PipelineContext(
        slot_id="morning",
        slot_label="Утренний",
        reference_local_dt=datetime(2026, 12, 21, 9, 0),
        bus=ArtifactBus(),
        subagent=MagicMock(spec=SubagentRunner),
        history=build_digest_history(()),
        session_factory=db_manager.session_factory,
    )
    ctx.bus.publish(
        GEO_TARGETS,
        GeoTarget("МГУ", 55.70, 37.53, None, role="current", source_modifier="world_city"),
    )
    mod = WeatherModifier(forecast_tomorrow=False, weather_client=mock_weather)
    await mod.run(ctx)

    assert len(ctx.bus.get(WEATHER_REPORTS)) == 1
    assert len(ctx.bus.get(COMPOSER_BRIEFS)) == 1
    assert ctx.bus.get(RICH_SECTIONS) == ()


@pytest.mark.asyncio
async def test_earth_news_modifier_verifies_doi_and_rejects_hallucinated_doi() -> None:
    """EarthNewsModifier publishes InputRichBlockDetails on verified DOI and raises SubagentError on unverified DOI."""
    paper = OpenAlexPaper(
        openalex_id="W999",
        doi="10.1038/s41561-026-00099-z",
        doi_url="https://doi.org/10.1038/s41561-026-00099-z",
        title="Deep ocean warming trends",
        publication_date="2026-11-01",
        journal="Nature Geoscience",
        authors=("D. Oceanographer",),
        cited_by_count=19,
        oa_url="",
        abstract="Argo float measurements confirm deep abyssal warming.",
    )
    mock_oa = MagicMock(spec=OpenAlexClient)
    mock_oa.search_papers = AsyncMock(return_value=(paper,))
    mock_oa.fetch_paper_by_doi = AsyncMock(return_value=paper)

    async def run_verified(
        spec: SubagentSpec[EarthScienceSubagentOutput],
        *,
        user_prompt: str,
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> EarthScienceSubagentOutput:
        _ = (user_prompt, on_step, on_llm_call)
        await spec.tools[0].handler({"query": "deep ocean"})
        return EarthScienceSubagentOutput(
            paper_doi=paper.doi,
            title_ru="Потепление глубинных вод океана",
            journal="Nature Geoscience",
            publication_date="2026-11-01",
            brief_summary="Буи Argo зафиксировали устойчивое потепление глубинных слоёв.",
            details_title="Методы и выводы исследования океана",
            methods_paragraph="Анализ 15 000 профилей буёв Argo по всем океаническим бассейнам.",
            results_paragraph="Температура ниже 2000 м выросла на 0.04°C за десятилетие.",
            conclusions_paragraph="Абиссальный океан аккумулирует значимую долю избыточного тепла.",
        )

    ctx_ok = _make_pipeline_ctx()
    mod = EarthNewsModifier(openalex_client=mock_oa)
    with patch.object(ctx_ok.subagent, "run", AsyncMock(side_effect=run_verified)):
        await mod.run(ctx_ok)

    sections = ctx_ok.bus.get(RICH_SECTIONS)
    assert len(sections) == 1
    assert isinstance(sections[0].blocks[0], InputRichBlockDetails)
    assert any(t.key == "earth_science_doi" and t.value == paper.doi for t in ctx_ok.bus.get(HISTORY_TAGS))

    async def run_hallucinated(
        spec: SubagentSpec[EarthScienceSubagentOutput],
        *,
        user_prompt: str,
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> EarthScienceSubagentOutput:
        _ = (spec, user_prompt, on_step, on_llm_call)
        return EarthScienceSubagentOutput(
            paper_doi="10.9999/fake.doi.2026",
            title_ru="Выдуманная статья",
            journal="Fake Journal",
            publication_date="2026-11-01",
            brief_summary="Выдуманный результат без проверки в базе OpenAlex.",
            details_title="Выдуманные детали",
            methods_paragraph="Выдуманная методика анализа спутниковых снимков без источника.",
            results_paragraph="Выдуманные численные показатели без подтверждения в OpenAlex.",
            conclusions_paragraph="Выдуманные выводы без реального рецензируемого источника.",
        )

    ctx_bad = _make_pipeline_ctx()
    with (
        patch.object(ctx_bad.subagent, "run", AsyncMock(side_effect=run_hallucinated)),
        pytest.raises(SubagentError, match="unverified DOI"),
    ):
        await mod.run(ctx_bad)
    assert ctx_bad.bus.get(RICH_SECTIONS) == ()


@pytest.mark.asyncio
async def test_immich_memory_modifier_builds_slideshow_for_diverse_same_day_photos() -> None:
    """ImmichMemoryModifier picks up to 3 visually distinct photos via dHash and emits InputRichBlockSlideshow."""
    day = date(2025, 8, 12)
    assets = (
        ImmichAsset("a1", day, datetime(2025, 8, 12, 10, 0), 55.70, 37.53, "Москва", "Россия", ""),
        ImmichAsset("a2", day, datetime(2025, 8, 12, 10, 1), 55.70, 37.53, "Москва", "Россия", ""),
        ImmichAsset("a3", day, datetime(2025, 8, 12, 15, 0), 55.72, 37.56, "Москва", "Россия", ""),
    )
    img_map = {
        "a1": _make_synthetic_jpeg("h_grad"),
        "a2": _make_synthetic_jpeg("h_grad_near"),
        "a3": _make_synthetic_jpeg("checker"),
    }
    mock_immich = MagicMock(spec=ImmichClient)
    mock_immich.list_album_images = AsyncMock(return_value=assets)
    def _get_photo(asset_id: str) -> bytes:
        return img_map[asset_id]

    mock_immich.download_photo = AsyncMock(side_effect=_get_photo)

    received_images: list[int] = []

    async def run_vision(
        spec: SubagentSpec[ImmichMemorySubagentOutput],
        *,
        user_prompt: str,
        images: tuple[bytes, ...] = (),
        labeled_images: tuple[tuple[str, bytes], ...] = (),
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> ImmichMemorySubagentOutput:
        _ = (spec, user_prompt, images, on_step, on_llm_call)
        received_images.append(len(labeled_images))
        return ImmichMemorySubagentOutput(
            place_title="Парк Горького, Москва",
            day_narrative_brief="Летняя прогулка по Москве с двумя разными ракурсами.",
            notable_details=("солнечный свет", "река"),
            photo_captions=(PhotoCaption(photo_index=1, caption="Утренний кадр"), PhotoCaption(photo_index=2, caption="Дневной кадр")),
        )

    ctx = _make_pipeline_ctx()
    mod = ImmichMemoryModifier(
        immich_client=mock_immich,
        album_id="alb-1",
        geocode_delay_sec=0.0,
    )
    with patch.object(ctx.subagent, "run", AsyncMock(side_effect=run_vision)):
        await mod.run(ctx)

    assert received_images == [2]
    assert len(ctx.bus.get(MEDIA_ASSETS)) == 2
    sections = ctx.bus.get(RICH_SECTIONS)
    assert len(sections) == 1
    assert isinstance(sections[0].blocks[0], InputRichBlockSlideshow)


@pytest.mark.asyncio
async def test_world_city_and_history_verify_footer_urls_against_searxng() -> None:
    """WorldCityModifier emits Map+Details and only keeps footer URLs verbatim returned by SearXNG."""
    verified_url = "https://en.wikipedia.org/wiki/Ushuaia"
    mock_sx = MagicMock(spec=SearxngClient)
    mock_sx.search = AsyncMock(
        return_value=(SearchSnippet(title="Ushuaia", url=verified_url, snippet="Tierra del Fuego"),)
    )

    city = WorldCity(1, "Ushuaia", "AR", -54.80, -68.30, 80000, 23)
    wc_mod = WorldCityModifier(
        world_cities=WorldCityCatalog({"AR": (city,)}),
        searxng_client=mock_sx,
    )

    async def run_wc(
        spec: SubagentSpec[WorldCitySubagentOutput],
        *,
        user_prompt: str,
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> WorldCitySubagentOutput:
        _ = (user_prompt, on_step, on_llm_call)
        await spec.tools[0].handler({"query": "Ushuaia"})
        return WorldCitySubagentOutput(
            russian_name="Ушуая",
            region_ru="Огненная Земля, Аргентина",
            brief_summary="Самый южный город мира на берегу пролива Бигл.",
            details_title="Подробнее об Ушуае",
            details_paragraphs=("Город расположен у подножия хребта Мартиаль.",),
            source_label="Wikipedia: Ushuaia",
            source_url=verified_url,
        )

    ctx_wc = _make_pipeline_ctx()
    with patch.object(ctx_wc.subagent, "run", AsyncMock(side_effect=run_wc)):
        await wc_mod.run(ctx_wc)

    wc_sec = ctx_wc.bus.get(RICH_SECTIONS)[0]
    assert isinstance(wc_sec.blocks[0], InputRichBlockMap)
    assert isinstance(wc_sec.blocks[1], InputRichBlockDetails)

    hist_mod = ThisDayInHistoryModifier(searxng_client=mock_sx)

    async def run_hist(
        spec: SubagentSpec[HistorySubagentOutput],
        *,
        user_prompt: str,
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> HistorySubagentOutput:
        _ = (spec, user_prompt, on_step, on_llm_call)
        return HistorySubagentOutput(
            year=1911,
            event_key="1911_amundsen_south_pole",
            event_title_ru="Экспедиция Амундсена",
            brief_summary="Экспедиция Руаля Амундсена достигла Южного полюса в декабре 1911 года.",
            details_title="Подробнее об экспедиции",
            details_paragraphs=("Команда Амундсена достигла полюса в декабре 1911 года.",),
            source_label="Hallucinated",
            source_url="https://fake.example.invalid/never-returned",
        )

    ctx_hist = _make_pipeline_ctx()
    with patch.object(ctx_hist.subagent, "run", AsyncMock(side_effect=run_hist)):
        await hist_mod.run(ctx_hist)

    hist_sec = ctx_hist.bus.get(RICH_SECTIONS)[0]
    assert isinstance(hist_sec.blocks[0], InputRichBlockDetails)
    assert len(hist_sec.blocks[0].blocks) == 1


def test_format_place_from_levels_joins_all_deduplicated_levels() -> None:
    """format_place_from_levels preserves the complete deduplicated address chain for the vision subagent."""
    kostroma = format_place_from_levels(
        levels=[
            PlaceLevel(kind="spot", label="Советская улица"),
            PlaceLevel(kind="district", label="Центральный район"),
            PlaceLevel(kind="city", label="Кострома"),
        ],
        exif_city="",
        exif_country="",
    )
    assert kostroma == "Советская улица, Центральный район, Кострома"

    tula = format_place_from_levels(
        levels=[
            PlaceLevel(kind="district", label="Советский территориальный округ"),
            PlaceLevel(kind="city", label="Тула"),
            PlaceLevel(kind="area", label="Тульская область"),
        ],
        exif_city="",
        exif_country="",
    )
    assert tula == "Советский территориальный округ, Тула, Тульская область"


@pytest.mark.asyncio
async def test_subagent_runner_reports_detailed_tool_trace_and_llm_call_count(
    tmp_path: Path,
    test_lexicon: LexiconRegistry,
) -> None:
    """SubagentRunner logs concrete tool actions and increments total LLM calls in admin trace."""
    prompts_dir = tmp_path / "trace_prompts"
    prompts_dir.mkdir()
    (prompts_dir / "earth_science.md").write_text("Test prompt.", encoding="utf-8")

    responses = [
        LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    call_id="c1",
                    name="search_papers",
                    arguments={"query": "media landscape mapping"},
                    raw_arguments="{}",
                ),
            ),
            finish_reason="tool_calls",
        ),
        LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    call_id="c2",
                    name="submit_result",
                    arguments={"headline": "Медиаландшафт регионов", "score": 9},
                    raw_arguments="{}",
                ),
            ),
            finish_reason="tool_calls",
        ),
    ]
    idx = {"i": 0}

    async def fake_complete(
        messages: list[ChatMessage],
        *,
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = (messages, tools)
        out = responses[idx["i"]]
        idx["i"] += 1
        return out

    llm = MagicMock(spec=OpenWebUiClient)
    llm.complete = AsyncMock(side_effect=fake_complete)

    async def fake_search_papers(args: dict[str, JsonValue]) -> dict[str, JsonValue]:
        _ = args
        return {"papers": [{"doi": "10.1000/a"}, {"doi": "10.1000/b"}]}

    recorder = DigestTraceRecorder()

    async def _on_step(stage: str) -> None:
        recorder.record_step(stage)

    runner = SubagentRunner(llm_client=llm, prompt_loader=PromptLoader(prompts_dir))
    spec = SubagentSpec(
        name="earth_science",
        prompt_name="earth_science",
        output_schema=_SampleSubagentOutput,
        tools=(
            SubagentTool(
                name="search_papers",
                schema={
                    "type": "function",
                    "function": {
                        "name": "search_papers",
                        "description": "Search OpenAlex papers.",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                    },
                },
                handler=fake_search_papers,
            ),
        ),
    )

    result = await runner.run(
        spec,
        user_prompt="Find paper.",
        on_step=_on_step,
        on_llm_call=recorder.record_llm_call,
    )
    assert isinstance(result, _SampleSubagentOutput)
    snap = recorder.snapshot()
    assert snap.llm_calls == 2
    assert any("search_papers(«media landscape mapping») → 2 статей" in line for line in snap.steps)
    assert any("готово ✓" in line for line in snap.steps)
    trace_html = format_admin_trace_html(
        l10n=test_lexicon.get("ru"),
        slot_label="Тестовый конструктор",
        is_test=True,
        base_word="компас",
        display_word="Компас",
        word_source="taste",
        trace=snap,
        slot_time_label="16:00",
    )
    assert "LLM: 2" in trace_html


def testformat_place_from_levels_keeps_area_for_small_village() -> None:
    """Small village place labels retain their enclosing municipality/county area."""
    label = format_place_from_levels(
        levels=[
            PlaceLevel(kind="city", label="Толстоухово"),
            PlaceLevel(kind="area", label="Калязинский муниципальный округ"),
        ],
        exif_city="",
        exif_country="",
    )
    assert label == "Толстоухово, Калязинский муниципальный округ"


def testvalidate_submitted_digest_rejects_first_person_feminine_slip() -> None:
    """submit_digest validates structured fields, gender slips, and strict section_id attachment."""
    bad_args: dict[str, JsonValue] = {
        "greeting": "Привет!",
        "blocks": [
            {
                "text": (
                    "Сегодня у нас мягкая погода. "
                    "Кстати, нашла кое-что невероятно интересное для тебя в свежем журнале."
                ),
                "section_id": None,
            }
        ],
        "closing": "Обнимаю тебя!",
    }
    submitted, err = validate_submitted_digest(arguments=bad_args)
    assert submitted is None
    assert "gender slip" in err.lower()

    good_args: dict[str, JsonValue] = {
        "greeting": "Привет!",
        "blocks": [
            {
                "text": (
                    "Ты видела свежее исследование? "
                    "Наша прогулка была такой уютной, и я нашёл кое-что классное для тебя."
                ),
                "section_id": "world_city",
            }
        ],
        "closing": "Обнимаю крепко!",
    }
    submitted_ok, err_ok = validate_submitted_digest(
        arguments=good_args,
        available_section_ids=frozenset({"world_city"}),
    )
    assert submitted_ok is not None
    assert err_ok == ""

    # Reject missing required section_id
    missing_sec, err_missing = validate_submitted_digest(
        arguments=good_args,
        available_section_ids=frozenset({"world_city", "immich_memory"}),
    )
    assert missing_sec is None
    assert "missing required section_id" in err_missing.lower()

    # Reject unknown section_id
    unknown_sec, err_unknown = validate_submitted_digest(
        arguments={
            "greeting": "Привет!",
            "blocks": [{"text": "Погода сегодня отличная и солнечная для прогулок.", "section_id": "fake_id"}],
            "closing": "Обнимаю!",
        },
        available_section_ids=frozenset({"world_city"}),
    )
    assert unknown_sec is None
    assert "unknown section_id" in err_unknown.lower()

    # Reject duplicate section_id
    dup_sec, err_dup = validate_submitted_digest(
        arguments={
            "greeting": "Привет!",
            "blocks": [
                {"text": "Первый блок с картой мира и погодой.", "section_id": "world_city"},
                {"text": "Второй блок с тем же самым идентификатором.", "section_id": "world_city"},
            ],
            "closing": "Обнимаю!",
        },
        available_section_ids=frozenset({"world_city"}),
    )
    assert dup_sec is None
    assert "duplicate section_id" in err_dup.lower()



def _make_tiny_space(*, npz_path: Path | None = None) -> NicknameSpace:
    words = np.asarray(["булочка", "пряник", "выдра", "суслик"], dtype=str)
    lemmas = words.copy()
    gender = np.asarray([1, 0, 1, 0], dtype=np.int8)
    number = np.zeros(4, dtype=np.int8)
    is_indeclinable = np.zeros(4, dtype=np.bool_)
    zipf = np.asarray([3.1, 2.8, 2.5, 2.4], dtype=np.float16)
    semantic = np.eye(4, dtype=np.float16)
    r_k = np.full(4, 0.2, dtype=np.float32)
    b_init = np.asarray([0.8, 0.7, 0.6, 0.5], dtype=np.float32)
    mu = np.asarray([0.1, -0.2, 0.3, -0.1, 0.05, 0.15], dtype=np.float32)
    w_pca = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.5, -0.5, 0.25, 0.0],
            [0.0, 0.25, -0.5, 0.5],
        ],
        dtype=np.float32,
    )
    meta_json = json.dumps(
        {
            "model_id": "Qwen/Qwen3-Embedding-4B",
            "instruction_template": "Instruct: Represent Russian noun\nQuery: {word}",
            "vocab_size": 4,
            "raw_dim": 6,
            "d_sem": 4,
            "csls_k": 2,
        }
    )
    target = npz_path if npz_path is not None else Path("/tmp/test_tiny_space.npz")
    np.savez(
        target,
        words=words,
        lemmas=lemmas,
        gender=gender,
        number=number,
        is_indeclinable=is_indeclinable,
        zipf=zipf,
        E=semantic,
        r_k=r_k,
        b_init=b_init,
        mu=mu,
        w_pca=w_pca,
        meta_json=np.asarray(meta_json),
    )
    return load_nickname_space(target)


def test_slotless_daily_planner_guarantees_and_spacing() -> None:
    """Slotless daily planner guarantees first-message required modifiers, spacing, and slot weight."""
    tools = build_composer_tools()
    assert len(tools) == 1
    fn = tools[0]["function"]
    assert isinstance(fn, dict)
    assert fn["name"] == "submit_digest"

    cfg = DigestSettings(
        window="09:00-22:00",
        daily_count="4-4",
        min_gap_minutes=90,
        modifiers_per_message="1-2",
        modifiers={
            "nickname": DigestModifierPolicy(placement=ModifierPlacement.EVERY, required=True, weight=0),
            "weather_today": DigestModifierPolicy(placement=ModifierPlacement.FIRST, required=True),
            "weather_tomorrow": DigestModifierPolicy(placement=ModifierPlacement.LAST, probability=0.7),
            "notes": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.9, max_per_day=1),
            "immich_memory": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.7, max_per_day=1),
            "world_city": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.5, max_per_day=1),
            "earth_news": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.35, max_per_day=1),
        },
        space_path="data/nicknames_space.npz",
        taste_count=15,
        explore_count=15,
        history_context_days=12,
    )
    registered = frozenset(cfg.modifiers.keys())
    tz = ZoneInfo("Europe/Moscow")
    plan = build_daily_plan(
        plan_date=date(2026, 12, 23),
        tz=tz,
        settings=cfg,
        registered_ids=registered,
    )
    assert len(plan.entries) == 4
    # First entry MUST have nickname and weather_today
    assert "nickname" in plan.entries[0].modifier_ids
    assert "weather_today" in plan.entries[0].modifier_ids
    # Every subsequent entry MUST also have unified nickname (EVERY) and NOT weather_today
    for entry in plan.entries[1:]:
        assert "nickname" in entry.modifier_ids
        assert "weather_today" not in entry.modifier_ids
    # Every timestamp inside [09:00, 22:00] and pairwise >= 90 min apart
    for idx, entry in enumerate(plan.entries):
        mins = entry.run_at.hour * 60 + entry.run_at.minute
        assert 9 * 60 <= mins <= 22 * 60
        if idx > 0:
            delta_min = (entry.run_at - plan.entries[idx - 1].run_at).total_seconds() / 60.0
            assert delta_min >= 90.0


@pytest.mark.asyncio
async def test_daily_plan_store_persistence_and_reroll() -> None:
    """DailyPlanStore persists plans in Redis and reroll keeps past entries intact."""
    redis_client = fakeredis.aioredis.FakeRedis()
    tz = ZoneInfo("Europe/Moscow")
    store = DailyPlanStore(redis_client, tz=tz)
    cfg = DigestSettings(
        window="09:00-22:00",
        daily_count="3-4",
        min_gap_minutes=90,
        modifiers_per_message="1-2",
        modifiers={
            "nickname": DigestModifierPolicy(placement=ModifierPlacement.EVERY, required=True, weight=0),
            "weather_today": DigestModifierPolicy(placement=ModifierPlacement.FIRST, required=True),
            "notes": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.7),
            "world_city": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.5),
        },
        space_path="data/nicknames_space.npz",
        taste_count=15,
        explore_count=15,
        history_context_days=12,
    )
    registered = frozenset(cfg.modifiers.keys())
    plan_a = await store.get_or_create_plan(
        plan_date=date(2026, 12, 23),
        settings=cfg,
        registered_ids=registered,
    )
    plan_b = await store.get_or_create_plan(
        plan_date=date(2026, 12, 23),
        settings=cfg,
        registered_ids=registered,
    )
    assert plan_a == plan_b

    midday = datetime(2026, 12, 23, 14, 0, tzinfo=tz)
    past_before = tuple(e for e in plan_a.entries if e.run_at <= midday)
    rerolled = await store.reroll_remaining_plan(
        now_local=midday,
        settings=cfg,
        registered_ids=registered,
    )
    assert rerolled.entries[: len(past_before)] == past_before
    for future_entry in rerolled.entries[len(past_before) :]:
        assert future_entry.run_at >= midday


def test_registry_resolves_weather_directly_without_separate_saved_places() -> None:
    """WeatherModifier loads saved_places internally; no separate saved_places modifier is needed."""
    weather_mock = AsyncMock()
    reg = ModifierRegistry(
        [
            WeatherModifier(forecast_tomorrow=False, weather_client=weather_mock),
        ]
    )
    resolved = reg.resolve(["weather_today"])
    assert [a.id for a in resolved] == ["weather_today"]


@pytest.mark.asyncio
async def test_unified_nickname_modifier_reuses_liked_morning_or_falls_back_to_rated_favorites(
    db_manager: DatabaseManager,
) -> None:
    """Unified NicknameModifier reuses today's ❤️-rated word (+1), else samples from word_overrides favorites."""
    tz = ZoneInfo("Europe/Moscow")
    now_local = datetime(2026, 12, 23, 15, 0, tzinfo=tz)
    space = _make_tiny_space()
    mod = NicknameModifier(
        space=space,
        taste_count=2,
        explore_count=2,
        history_context_days=7,
    )
    async with db_manager.session_factory() as session:
        user = User(telegram_id=777, full_name="Arina", username="arina", lang="ru", is_authorized=True)
        session.add(user)
        await session.flush()
        repo = SunshineRepository(session)
        await repo.upsert_word_override(
            word="Солнышко", status=WordOverrideStatus.FAVORITE, gender="neut",
        )
        morning = await repo.create_digest(
            slot_id="plan_1",
            html_text="Привет!",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "мандаринка"),
                ("nickname", "display_word", "мандаринка"),
                ("nickname", "word_source", "taste"),
            ),
        )
        morning.created_at = datetime(2026, 12, 23, 6, 30, tzinfo=UTC)
        await repo.set_reaction(morning.id, DigestReaction.MEH)
        await session.commit()

    # Case 1: today's primary digest rated MEH (-1) -> picks from word_overrides favorite pool
    bus1 = ArtifactBus()
    ctx1 = PipelineContext(
        slot_id="plan_2",
        slot_label="Выпуск #2",
        reference_local_dt=now_local,
        bus=bus1,
        subagent=AsyncMock(),
        history=build_digest_history(()),
        session_factory=db_manager.session_factory,
    )
    await mod.run(ctx1)
    briefs1 = bus1.get(COMPOSER_BRIEFS)
    assert len(briefs1) == 1
    assert "«солнышко»" in briefs1[0].body
    assert "<b>солнышко</b>" not in briefs1[0].body
    sels1 = bus1.get(NICKNAME_SELECTIONS)
    assert len(sels1) == 1
    assert sels1[0].base_word == "солнышко"
    assert sels1[0].word_source == "favorite"

    # Case 2: today's morning digest upgraded to LIKE (+1) -> reuses today's primary word
    async with db_manager.session_factory() as session:
        repo = SunshineRepository(session)
        await repo.set_reaction(morning.id, DigestReaction.LIKE)
        await session.commit()

    bus2 = ArtifactBus()
    ctx2 = PipelineContext(
        slot_id="plan_2",
        slot_label="Выпуск #2",
        reference_local_dt=now_local,
        bus=bus2,
        subagent=AsyncMock(),
        history=build_digest_history(()),
        session_factory=db_manager.session_factory,
    )
    await mod.run(ctx2)
    briefs2 = bus2.get(COMPOSER_BRIEFS)
    assert len(briefs2) == 1
    assert "«мандаринка»" in briefs2[0].body
    sels2 = bus2.get(NICKNAME_SELECTIONS)
    assert len(sels2) == 1
    assert sels2[0].word_source == "today_liked"

    # Case 3: word_overrides inject positive & negative taste anchors into SamplerState
    now_utc = datetime.now(UTC)
    state = build_sampler_state(
        digest_nicknames=(),
        cooldown_words=set(),
        space=space,
        now_utc=now_utc,
        word_overrides=[
            WordOverride(
                word=str(space.words[0]),
                lemma=str(space.words[0]),
                status=WordOverrideStatus.FAVORITE.value,
                gender="masc",
                updated_at=now_utc,
            ),
            WordOverride(
                word=str(space.words[1]),
                lemma=str(space.words[1]),
                status=WordOverrideStatus.BLOCKED.value,
                gender="femn",
                updated_at=now_utc,
            ),
        ],
    )
    assert len(state.likes) == 1
    assert state.likes[0].word_index == 0
    assert state.likes[0].weight == 1.0
    assert len(state.dislikes) == 1
    assert state.dislikes[0].word_index == 1


@pytest.mark.asyncio
async def test_append_words_to_space_and_embedder_client(tmp_path: Path) -> None:
    """Projects raw vectors via exact `(raw - mu) @ w_pca`, preserves float16, and validates fail-fast."""
    npz_path = tmp_path / "space.npz"
    space = _make_tiny_space(npz_path=npz_path)
    store = NicknameSpaceStore(path=npz_path, space=space)
    raw_dim = int(space.mu.shape[0])
    vec_raw = [2.0, -1.0, 0.5, 1.5, 0.25, -0.75]

    prompts = format_embedding_prompts(space, ["Мурзилка"])
    assert prompts == ["Instruct: Represent Russian noun\nQuery: мурзилка"]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content.decode("utf-8"))
        assert body["input"] == prompts
        return httpx.Response(
            200,
            json={"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": vec_raw}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        embedder = EmbedderClient(http_client=client, endpoint_url="http://embedder:8090/v1/embeddings")
        raw_vectors = await embedder.embed_texts(prompts, expected_dim=raw_dim)

    assert raw_vectors.shape == (1, raw_dim)
    norm_val = float(np.sqrt(float(np.dot(raw_vectors[0], raw_vectors[0]))))
    assert abs(norm_val - 1.0) < 1e-5

    # Exact mathematical parity with offline build_nickname_space.py formula
    expected_proj = (raw_vectors.astype(np.float64) - space.mu.astype(np.float64)) @ space.w_pca.astype(
        np.float64
    )
    expected_proj = expected_proj / np.linalg.norm(expected_proj, axis=1, keepdims=True)
    actual_proj = project_raw_embeddings(raw_vectors=raw_vectors, mu=space.mu, w_pca=space.w_pca)
    assert float(np.dot(actual_proj[0], expected_proj[0])) > 0.999999

    added = await store.append_words(["мурзилка"], raw_vectors)
    assert added == 1
    assert "мурзилка" in store.space.word_to_index

    # Verify on-disk dtypes (float16 E & zipf, float32 mu & w_pca, zipf=0.0 for OOV)
    with np.load(npz_path, allow_pickle=False) as raw_npz:
        assert raw_npz["E"].dtype == np.float16
        assert raw_npz["zipf"].dtype == np.float16
        assert raw_npz["mu"].dtype == np.float32
        assert raw_npz["w_pca"].dtype == np.float32

    reloaded = load_nickname_space(npz_path)
    idx = reloaded.word_to_index["мурзилка"]
    assert float(reloaded.zipf[idx]) == 0.0
    assert float(np.dot(reloaded.semantic[idx], expected_proj[0])) > 0.999

    # Fail-fast when raw_dim mismatches space.mu
    with pytest.raises(SamplerError, match="dim mismatch"):
        await store.append_words(["новое"], np.ones((1, 2), dtype=np.float32))

    # Fail-fast when .npz is missing mu / w_pca
    broken_path = tmp_path / "broken_no_pca.npz"
    np.savez(
        broken_path,
        words=space.words,
        lemmas=space.lemmas,
        gender=space.gender,
        number=space.number,
        is_indeclinable=space.is_indeclinable,
        zipf=space.zipf.astype(np.float16),
        E=space.semantic.astype(np.float16),
        r_k=space.r_k,
        b_init=space.b_init,
        meta_json=np.asarray("{}"),
    )
    with pytest.raises(SamplerError, match="Missing keys"):
        load_nickname_space(broken_path)


def test_embedder_server_command_and_strict_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embedder sidecar uses verified llama-embedding CLI flags, preserves multiline prompts, and fails fast."""
    server_path = Path(__file__).resolve().parents[1] / "embedder" / "server.py"
    spec = importlib.util.spec_from_file_location("embedder_server_mod", server_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "embedder_server_mod", mod)
    spec.loader.exec_module(mod)

    prompt_1 = "Instruct: test\nQuery: котик"
    prompt_2 = "Instruct: test\nQuery: булочка"
    cmd = mod.build_llama_embedding_cmd(
        binary="/app/llama-embedding",
        model_path=Path("/models/Qwen3-Embedding-4B-Q4_K_M.gguf"),
        threads=4,
        texts=[prompt_1, prompt_2],
    )
    assert cmd == [
        "/app/llama-embedding",
        "-m",
        "/models/Qwen3-Embedding-4B-Q4_K_M.gguf",
        "-t",
        "4",
        "-c",
        "512",
        "-b",
        "512",
        "-ub",
        "512",
        "--pooling",
        "last",
        "--embd-normalize",
        "2",
        "--embd-output-format",
        "json",
        "--embd-separator",
        "<#sep#>",
        "-p",
        f"{prompt_1}<#sep#>{prompt_2}",
    ]
    assert "--no-display-prompt" not in cmd

    with pytest.raises(ValueError, match="empty"):
        mod.build_llama_embedding_cmd(
            binary="/app/llama-embedding",
            model_path=Path("/models/Qwen3-Embedding-4B-Q4_K_M.gguf"),
            threads=4,
            texts=[],
        )

    with pytest.raises(ValueError, match="separator"):
        mod.build_llama_embedding_cmd(
            binary="/app/llama-embedding",
            model_path=Path("/models/Qwen3-Embedding-4B-Q4_K_M.gguf"),
            threads=4,
            texts=["bad<#sep#>prompt"],
        )

    sample_stdout = (
        '{\n'
        '  "object": "list",\n'
        '  "data": [\n'
        '    {\n'
        '      "object": "embedding",\n'
        '      "index": 0,\n'
        '      "embedding": [0.6000000,0.8000000]\n'
        '    }\n'
        '  ]\n'
        '}\n'
        '\nllama_perf_context_print: eval time = 10.0 ms\n'
    )
    assert mod.extract_vectors(sample_stdout) == [[0.6, 0.8]]

    for key in ("EMBEDDER_HOST", "EMBEDDER_PORT", "EMBEDDER_MODEL_PATH", "EMBEDDER_BIN", "EMBEDDER_THREADS"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="EMBEDDER_HOST"):
        mod.load_embedder_config()


def test_daily_planner_first_and_last_placement_places_notes_in_both_edge_slots() -> None:
    """FIRST_AND_LAST required modifiers appear in both first and last slots (or last only mid-day)."""
    settings = DigestSettings(
        window="09:00-22:00",
        daily_count="4",
        min_gap_minutes=90,
        edge_jitter_minutes=30,
        modifiers_per_message="1-2",
        modifiers={
            "nickname": DigestModifierPolicy(placement=ModifierPlacement.EVERY, required=True, weight=0),
            "weather_today": DigestModifierPolicy(placement=ModifierPlacement.FIRST, required=True),
            "weather_tomorrow": DigestModifierPolicy(placement=ModifierPlacement.LAST, required=True),
            "notes": DigestModifierPolicy(
                placement=ModifierPlacement.FIRST_AND_LAST,
                required=True,
                max_per_day=2,
            ),
            "immich_memory": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.35),
            "world_city": DigestModifierPolicy(placement=ModifierPlacement.ANY, probability=0.35),
        },
        space_path="data/nicknames_space.npz",
        taste_count=15,
        explore_count=15,
        history_context_days=12,
    )
    reg = frozenset(settings.modifiers.keys())
    full_plan = build_daily_plan(
        plan_date=date(2026, 12, 25),
        tz=ZoneInfo("Europe/Moscow"),
        settings=settings,
        registered_ids=reg,
    )
    assert len(full_plan.entries) == 4
    assert "notes" in full_plan.entries[0].modifier_ids
    assert "notes" in full_plan.entries[-1].modifier_ids
    assert "notes" not in full_plan.entries[1].modifier_ids
    assert "notes" not in full_plan.entries[2].modifier_ids

    midday_plan = build_daily_plan(
        plan_date=date(2026, 12, 25),
        tz=ZoneInfo("Europe/Moscow"),
        settings=settings,
        registered_ids=reg,
        start_minute_override=14 * 60,
        count_override=3,
        allow_first_placement=False,
    )
    assert len(midday_plan.entries) == 3
    assert "notes" not in midday_plan.entries[0].modifier_ids
    assert "notes" in midday_plan.entries[-1].modifier_ids


def test_registry_resolve_never_auto_pulls_thematic_geo_providers() -> None:
    """ModifierRegistry.resolve does not auto-pull world_city or immich_memory for weather_today."""
    weather = WeatherModifier(forecast_tomorrow=False, weather_client=MagicMock())
    world = WorldCityModifier(world_cities=MagicMock())
    immich = ImmichMemoryModifier(immich_client=MagicMock(), album_id="alb-1")
    reg = ModifierRegistry([world, immich, weather])

    resolved_weather_only = [m.id for m in reg.resolve(["weather_today"])]
    assert resolved_weather_only == ["weather_today"]

    resolved_with_world = [m.id for m in reg.resolve(["weather_today", "world_city"])]
    assert resolved_with_world == ["weather_today", "world_city"]

    resolved_world_only = [m.id for m in reg.resolve(["world_city"])]
    assert resolved_world_only == ["world_city"]


def test_daily_planner_prevents_empty_slots_and_caps_by_content_capacity() -> None:
    """Two-pass allocation guarantees every slot has content and caps count when optional pool is small."""
    full_settings = DigestSettings(
        window="09:00-22:00",
        daily_count="6",
        min_gap_minutes=90,
        edge_jitter_minutes=30,
        modifiers_per_message="1-2",
        modifiers={
            "nickname": DigestModifierPolicy(placement=ModifierPlacement.EVERY, required=True, weight=0),
            "notes": DigestModifierPolicy(placement=ModifierPlacement.FIRST_AND_LAST, required=True, max_per_day=2, weight=0),
            "weather_today": DigestModifierPolicy(placement=ModifierPlacement.FIRST, required=True, weight=1),
            "weather_tomorrow": DigestModifierPolicy(placement=ModifierPlacement.LAST, required=True, weight=1),
            "immich_memory": DigestModifierPolicy(placement=ModifierPlacement.ANY, max_per_day=1, weight=1),
            "world_city": DigestModifierPolicy(placement=ModifierPlacement.ANY, max_per_day=1, weight=1),
            "earth_news": DigestModifierPolicy(placement=ModifierPlacement.ANY, max_per_day=1, weight=1),
            "this_day_in_history": DigestModifierPolicy(placement=ModifierPlacement.ANY, max_per_day=1, weight=1),
        },
        space_path="data/nicknames_space.npz",
        taste_count=15,
        explore_count=15,
        history_context_days=12,
    )
    reg = frozenset(full_settings.modifiers.keys())
    for _ in range(25):
        plan = build_daily_plan(
            plan_date=date(2026, 12, 25),
            tz=ZoneInfo("Europe/Moscow"),
            settings=full_settings,
            registered_ids=reg,
        )
        assert len(plan.entries) == 6
        for entry in plan.entries:
            slot_weight = sum(full_settings.modifiers[m].weight for m in entry.modifier_ids)
            assert slot_weight >= 1, f"Empty content slot detected: {entry.modifier_ids}"

    # When only 2 optional modifiers are registered, count is capped at 1 (first) + 1 (last) + 2 = 4.
    small_reg = frozenset(
        {"nickname", "notes", "weather_today", "weather_tomorrow", "immich_memory", "world_city"}
    )
    capped = build_daily_plan(
        plan_date=date(2026, 12, 25),
        tz=ZoneInfo("Europe/Moscow"),
        settings=full_settings,
        registered_ids=small_reg,
    )
    assert len(capped.entries) == 4


def test_word_rating_gender_inference_and_npz_storage(tmp_path: Path) -> None:
    """Automatic gender resolution classifies Russian OOV pet names and persists real gender codes in .npz."""
    assert infer_russian_gender("пусяндрий") == "masc"
    assert infer_russian_gender("котик") == "masc"
    assert infer_russian_gender("муся") == "femn"
    assert infer_russian_gender("кнопа") == "femn"
    assert infer_russian_gender("солнышко") == "neut"
    assert resolve_word_gender("пусяндрий") == "masc"
    assert resolve_word_gender("пусяндрий", explicit_gender="femn") == "femn"

    space_path = tmp_path / "space.npz"
    rng = np.random.default_rng(7)
    raw_e = rng.standard_normal((12, 4)).astype(np.float32)
    raw_e /= np.linalg.norm(raw_e, axis=1, keepdims=True)
    np.savez(
        space_path,
        words=np.asarray([f"слово{i}" for i in range(12)], dtype=str),
        lemmas=np.asarray([f"слово{i}" for i in range(12)], dtype=str),
        gender=np.full(12, 1, dtype=np.int8),
        number=np.zeros(12, dtype=np.int8),
        is_indeclinable=np.zeros(12, dtype=np.bool_),
        zipf=np.full(12, 4.0, dtype=np.float16),
        E=raw_e.astype(np.float16),
        r_k=np.full(12, 0.2, dtype=np.float32),
        b_init=np.zeros(12, dtype=np.float32),
        mu=np.zeros(4, dtype=np.float32),
        w_pca=np.eye(4, dtype=np.float32),
        meta_json=np.asarray('{"csls_k": 5, "instruction_template": "word: {word}"}'),
    )
    space = load_nickname_space(space_path)
    updated = append_words_to_space_file(
        path=space_path,
        space=space,
        new_words=["пусяндрий", "муся", "солнышко"],
        raw_vectors=np.eye(4, dtype=np.float32)[:3],
        genders=["masc", "femn", "neut"],
    )
    assert GENDER_LABELS[int(updated.gender[updated.word_to_index["пусяндрий"]])] == "masc"
    assert GENDER_LABELS[int(updated.gender[updated.word_to_index["муся"]])] == "femn"
    assert GENDER_LABELS[int(updated.gender[updated.word_to_index["солнышко"]])] == "neut"


@pytest.mark.asyncio
async def test_notes_exclude_past_dates_and_past_today_times(db_manager: DatabaseManager) -> None:
    """list_relevant_notes excludes yesterday's notes and today's notes whose event_time has already passed."""
    today = date(2026, 12, 25)
    async with db_manager.session_factory() as session:
        repo = SunshineRepository(session)
        await repo.create_note(
            author_telegram_id=1,
            raw_text="вчерашнее",
            summary="Вчерашняя задача",
            event_date=date(2026, 12, 24),
            event_time=time(21, 0),
            expires_at=None,
        )
        await repo.create_note(
            author_telegram_id=1,
            raw_text="утреннее сегодня",
            summary="Утренняя задача",
            event_date=today,
            event_time=time(9, 0),
            expires_at=None,
        )
        n_evening = await repo.create_note(
            author_telegram_id=1,
            raw_text="вечернее сегодня",
            summary="Вечерняя задача",
            event_date=today,
            event_time=time(19, 30),
            expires_at=None,
        )
        n_tomorrow = await repo.create_note(
            author_telegram_id=1,
            raw_text="завтрашнее",
            summary="Поездка в Абрамцево",
            event_date=date(2026, 12, 26),
            event_time=time(10, 0),
            expires_at=None,
        )
        await session.commit()

        relevant = await repo.list_relevant_notes(
            ref_date=today,
            horizon_days=2,
            now_local_time=time(12, 0),
        )
        assert [n.id for n in relevant] == [n_evening.id, n_tomorrow.id]


@pytest.mark.asyncio
async def test_nickname_modifier_avoids_back_to_back_repeats_via_db_and_emits_gender(
    db_manager: DatabaseManager,
) -> None:
    """NicknameModifier avoids repeating the last DB digest word and passes grammatical gender to composer."""
    tz = ZoneInfo("Europe/Moscow")
    async with db_manager.session_factory() as session:
        user = User(telegram_id=888, full_name="Arina", username="arina2", lang="ru", is_authorized=True)
        session.add(user)
        await session.flush()
        repo = SunshineRepository(session)
        await repo.upsert_word_override(word="пусяндрий", status=WordOverrideStatus.FAVORITE, gender="masc")
        await repo.upsert_word_override(word="муся", status=WordOverrideStatus.FAVORITE, gender="femn")
        morning = await repo.create_digest(
            slot_id="plan_1",
            html_text="Утро!",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "кактус"),
                ("nickname", "display_word", "кактус"),
                ("nickname", "word_source", "explore"),
            ),
        )
        morning.created_at = datetime(2026, 12, 25, 6, 30, tzinfo=UTC)
        await session.commit()

    mod = NicknameModifier(
        space=_make_tiny_space(),
        taste_count=2,
        explore_count=2,
        history_context_days=7,
    )
    chosen_sequence: list[str] = []
    for step_idx in range(4):
        ctx = PipelineContext(
            slot_id=f"plan_{step_idx + 2}",
            slot_label="Дневной",
            reference_local_dt=datetime(2026, 12, 25, 13 + step_idx, 0, tzinfo=tz),
            bus=ArtifactBus(),
            subagent=MagicMock(spec=SubagentRunner),
            history=build_digest_history(()),
            session_factory=db_manager.session_factory,
        )
        await mod.run(ctx)
        briefs = ctx.bus.get(COMPOSER_BRIEFS)
        sels = ctx.bus.get(NICKNAME_SELECTIONS)
        assert len(briefs) == 1
        assert len(sels) == 1
        body = briefs[0].body
        picked = sels[0].base_word
        if picked == "пусяндрий":
            assert "мужской род" in body
        else:
            assert picked == "муся"
            assert "женский род" in body
        chosen_sequence.append(picked)
        async with db_manager.session_factory() as session:
            d = await SunshineRepository(session).create_digest(
                slot_id=f"plan_{step_idx + 2}",
                html_text="День!",
                features=(
                    ("nickname", "active", "1"),
                    ("nickname", "word", picked),
                    ("nickname", "display_word", picked),
                    ("nickname", "word_source", "favorite"),
                ),
            )
            d.created_at = datetime(2026, 12, 25, 10 + step_idx, 0, tzinfo=UTC)
            await session.commit()

    for prev_w, next_w in itertools.pairwise(chosen_sequence):
        assert prev_w != next_w


def test_immich_subagent_output_accepts_scene_type() -> None:
    """ImmichMemorySubagentOutput validates explicit scene_type values."""
    out = ImmichMemorySubagentOutput(
        scene_type="solo_portrait",
        place_title="Москва",
        day_narrative_brief="Один бытовой кадр в помещении с мягким дневным светом.",
        photo_captions=(PhotoCaption(photo_index=1, caption="Спокойный портрет днём"),),
        notable_details=("Мягкий свет",),
    )
    assert out.scene_type == "solo_portrait"


@pytest.mark.asyncio
async def test_subagent_runner_forces_submit_only_on_final_step(tmp_path: Path) -> None:
    """On the final step (`step == max_steps`), SubagentRunner hides research tools and exposes only submit_result."""
    prompts_dir = tmp_path / "prompts_final_step"
    prompts_dir.mkdir()
    (prompts_dir / "sub_final.md").write_text("System", encoding="utf-8")

    class _Out(BaseModel):
        value: str = Field(min_length=1)

    seen_tool_names_by_step: list[tuple[str, ...]] = []

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
    ) -> LlmResponse:
        del messages
        step_names: list[str] = []
        for t in (tools if tools is not None else ()):
            fn = t.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                step_names.append(str(fn["name"]))
        names = tuple(step_names)
        seen_tool_names_by_step.append(names)
        if len(seen_tool_names_by_step) == 1:
            return LlmResponse(
                content="",
                tool_calls=(LlmToolCall("c1", "search_web", {"query": "test"}, "{}"),),
                finish_reason="tool_calls",
            )
        return LlmResponse(
            content="",
            tool_calls=(LlmToolCall("c2", "submit_result", {"value": "done"}, "{}"),),
            finish_reason="tool_calls",
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    runner = SubagentRunner(llm_client=mock_llm, prompt_loader=PromptLoader(prompts_dir))
    search_tool = SubagentTool(
        name="search_web",
        schema={
            "type": "function",
            "function": {"name": "search_web", "description": "s", "parameters": {"type": "object"}},
        },
        handler=AsyncMock(return_value={"results": []}),
    )
    spec = SubagentSpec(
        name="test_final",
        prompt_name="sub_final",
        output_schema=_Out,
        tools=(search_tool,),
        max_steps=2,
    )
    out = await runner.run(spec, user_prompt="go")
    assert out.value == "done"
    assert seen_tool_names_by_step == [("search_web", "submit_result"), ("submit_result",)]


@pytest.mark.asyncio
async def test_searxng_tool_allows_up_to_eight_calls_and_requests_eight_snippets() -> None:
    """make_searxng_search_tool defaults to 8 calls and requests 8 snippets per query."""
    mock_searx = MagicMock(spec=SearxngClient)
    mock_searx.search = AsyncMock(return_value=[])
    verified: set[str] = set()
    tool = make_searxng_search_tool(mock_searx, verified_urls=verified)

    for idx in range(8):
        res = await tool.handler({"query": f"q{idx}"})
        assert "error" not in res
    ninth = await tool.handler({"query": "q8"})
    assert "error" in ninth
    assert mock_searx.search.await_count == 8
    assert mock_searx.search.await_args is not None
    assert mock_searx.search.await_args.kwargs["limit"] == 8


def test_make_user_message_interleaves_labeled_images_strictly() -> None:
    """make_user_message places each text label immediately before its image_url payload."""
    img1 = _make_synthetic_jpeg("h_grad")
    img2 = _make_synthetic_jpeg("checker")
    msg = make_user_message(
        "Context header",
        labeled_images=(("Фото 1 (15:05, Тула):", img1), ("Фото 2 (15:08, Тула):", img2)),
    )
    content = msg["content"]
    assert isinstance(content, list)
    assert len(content) == 5
    assert content[0] == {"type": "text", "text": "Context header"}
    assert content[1] == {"type": "text", "text": "Фото 1 (15:05, Тула):"}
    assert isinstance(content[2], dict)
    assert content[2]["type"] == "image_url"
    assert content[3] == {"type": "text", "text": "Фото 2 (15:08, Тула):"}
    assert isinstance(content[4], dict)
    assert content[4]["type"] == "image_url"


@pytest.mark.asyncio
async def test_immich_memory_maps_captions_by_explicit_photo_index_and_validates_bijection() -> None:
    """ImmichMemoryModifier binds captions by photo_index even out-of-order and rejects broken bijections."""
    day = date(2026, 10, 3)
    assets = (
        ImmichAsset("cats", day, datetime(2026, 10, 3, 15, 5), 54.19, 37.61, "Тула", "Россия", ""),
        ImmichAsset("cathedral", day, datetime(2026, 10, 3, 15, 8), 54.19, 37.62, "Тула", "Россия", ""),
    )
    img_map = {
        "cats": _make_synthetic_jpeg("h_grad"),
        "cathedral": _make_synthetic_jpeg("checker"),
    }
    mock_immich = MagicMock(spec=ImmichClient)
    mock_immich.list_album_images = AsyncMock(return_value=assets)
    def _get_photo(asset_id: str) -> bytes:
        return img_map[asset_id]

    mock_immich.download_photo = AsyncMock(side_effect=_get_photo)

    captured_spec: list[SubagentSpec[ImmichMemorySubagentOutput]] = []
    captured_labels: list[tuple[str, ...]] = []

    async def run_reversed(
        spec: SubagentSpec[ImmichMemorySubagentOutput],
        *,
        user_prompt: str,
        images: tuple[bytes, ...] = (),
        labeled_images: tuple[tuple[str, bytes], ...] = (),
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> ImmichMemorySubagentOutput:
        _ = (user_prompt, images, on_step, on_llm_call)
        captured_spec.append(spec)
        captured_labels.append(tuple(lbl for lbl, _ in labeled_images))
        return ImmichMemorySubagentOutput(
            place_title="Тульский кремль, Тула",
            day_narrative_brief="Осенняя прогулка по Туле с керамическими котами и собором.",
            notable_details=("коты", "собор"),
            photo_captions=(
                PhotoCaption(photo_index=2, caption="Портрет на фоне собора"),
                PhotoCaption(photo_index=1, caption="Пара керамических котов"),
            ),
        )

    ctx = _make_pipeline_ctx()
    mod = ImmichMemoryModifier(immich_client=mock_immich, album_id="alb-tula", geocode_delay_sec=0.0)
    with patch.object(ctx.subagent, "run", AsyncMock(side_effect=run_reversed)):
        await mod.run(ctx)

    assert len(captured_labels) == 1
    assert len(captured_labels[0]) == 2
    assert "Кадр 1" in captured_labels[0][0]
    assert "Кадр 2" in captured_labels[0][1]

    sections = ctx.bus.get(RICH_SECTIONS)
    assert len(sections) == 1
    slideshow = sections[0].blocks[0]
    assert isinstance(slideshow, InputRichBlockSlideshow)
    assert len(slideshow.blocks) == 2
    # Photo 1 (15:05) must get caption for photo_index=1, Photo 2 (15:08) must get caption for photo_index=2
    block0, block1 = slideshow.blocks[0], slideshow.blocks[1]
    assert isinstance(block0, InputRichBlockPhoto)
    assert isinstance(block1, InputRichBlockPhoto)
    assert block0.caption is not None
    assert block1.caption is not None
    cap1_text = str(block0.caption)
    cap2_text = str(block1.caption)
    assert "Пара керамических котов" in cap1_text
    assert "Портрет на фоне собора" in cap2_text

    # post_validate must reject duplicate / out-of-range indices
    validator = captured_spec[0].post_validate
    assert validator is not None
    bad_dup = ImmichMemorySubagentOutput(
        place_title="Тула",
        day_narrative_brief="Осенняя прогулка по Туле с керамическими котами и собором.",
        notable_details=("коты",),
        photo_captions=(
            PhotoCaption(photo_index=1, caption="Кадр 1"),
            PhotoCaption(photo_index=1, caption="Дубль 1"),
        ),
    )
    assert validator(bad_dup) is not None
    bad_oob = ImmichMemorySubagentOutput(
        place_title="Тула",
        day_narrative_brief="Осенняя прогулка по Туле с керамическими котами и собором.",
        notable_details=("коты",),
        photo_captions=(
            PhotoCaption(photo_index=1, caption="Кадр 1"),
            PhotoCaption(photo_index=3, caption="Лишний индекс"),
        ),
    )
    assert validator(bad_oob) is not None


def test_weighted_favorite_sampling_uses_universal_feedback_multiplier(monkeypatch: pytest.MonkeyPatch) -> None:
    """pick_weighted_favorite weights candidates by universal feedback_multiplier and excludes last lemma."""
    w_high = FavoriteWordCandidate(
        lemma="пусяндрий",
        word="пусяндрий",
        gender="masc",
        multiplier=feedback_multiplier((1, 1, 1, 1, 1)),  # 2^(5/10) = sqrt(2)
    )
    w_low = FavoriteWordCandidate(
        lemma="кнопа",
        word="кнопа",
        gender="femn",
        multiplier=feedback_multiplier((-1, -1, -1, -1, -1)),  # 2^(-5/10) = 1/sqrt(2)
    )
    assert w_high.multiplier == pytest.approx(2.0 ** 0.5)
    assert w_low.multiplier == pytest.approx(2.0 ** -0.5)

    # Low ticket hits w_high, high ticket hits w_low
    monkeypatch.setattr("bot_core.application.pipeline.modifiers.nickname.secrets.randbelow", lambda _n: 0)
    assert pick_weighted_favorite((w_high, w_low)).word == "пусяндрий"
    monkeypatch.setattr("bot_core.application.pipeline.modifiers.nickname.secrets.randbelow", lambda n: n - 1)
    assert pick_weighted_favorite((w_high, w_low)).word == "кнопа"

    # When exclude_lemma matches w_high and len > 1, only w_low remains
    picked_excl = pick_weighted_favorite((w_high, w_low), exclude_lemma="пусяндрий")
    assert picked_excl.word == "кнопа"

    # When only 1 favorite exists, exclude_lemma still returns it instead of failing
    picked_single = pick_weighted_favorite((w_high,), exclude_lemma="пусяндрий")
    assert picked_single.word == "пусяндрий"


@pytest.mark.asyncio
async def test_is_admin_filter_and_router_wiring() -> None:
    """IsAdminFilter gates non-admins and is wired to both admin_panel_router and sunshine_admin_router."""
    flt = IsAdminFilter()
    admin_user = User(telegram_id=1, full_name="Admin", role="admin")
    regular_user = User(telegram_id=2, full_name="User", role="user")
    dummy_event = MagicMock()

    assert await flt(dummy_event, user=admin_user) is True
    assert await flt(dummy_event, user=regular_user) is False
    assert await flt(dummy_event, user=None) is False

    for rtr in (admin_panel_router, sunshine_admin_router):
        msg_allowed, _ = await rtr.message.check_root_filters(dummy_event, user=admin_user)
        msg_denied, _ = await rtr.message.check_root_filters(dummy_event, user=regular_user)
        cb_allowed, _ = await rtr.callback_query.check_root_filters(dummy_event, user=admin_user)
        cb_denied, _ = await rtr.callback_query.check_root_filters(dummy_event, user=regular_user)
        assert msg_allowed is True
        assert msg_denied is False
        assert cb_allowed is True
        assert cb_denied is False


@pytest.mark.asyncio
async def test_create_structured_note_unifies_ttl_and_past_time_guard(
    db_manager: DatabaseManager,
) -> None:
    """create_structured_note enforces past-time validation and canonical UTC TTL in one SSOT helper."""
    tz = ZoneInfo("Europe/Moscow")
    now_local = datetime(2026, 12, 28, 15, 0, tzinfo=tz)

    async with db_manager.session_factory() as session:
        # Past time today is rejected when reject_past_time=True
        with pytest.raises(NotePastTimeError, match="already in the past"):
            await create_structured_note(
                session=session,
                author_telegram_id=101,
                raw_text="в 10:00 созвон",
                summary="Созвон",
                event_date=date(2026, 12, 28),
                event_time=time(10, 0),
                now_local=now_local,
                tz=tz,
                reject_past_time=True,
            )

        # Future time today succeeds and expires at 23:59:59 local time in UTC
        note = await create_structured_note(
            session=session,
            author_telegram_id=101,
            raw_text="в 18:30 ужин",
            summary="Ужин",
            event_date=date(2026, 12, 28),
            event_time=time(18, 30),
            now_local=now_local,
            tz=tz,
            reject_past_time=True,
        )
        assert note.id is not None
        assert note.summary == "Ужин"
        assert note.expires_at == datetime(2026, 12, 28, 23, 59, 59, tzinfo=tz).astimezone(UTC)


def test_thematic_modifiers_have_no_in_memory_deque_state() -> None:
    """All thematic modifiers rely strictly on DB-backed ctx.history with zero in-memory deque caches."""
    wc = WorldCityModifier(world_cities=WorldCityCatalog({}))
    im = ImmichMemoryModifier(immich_client=MagicMock(spec=ImmichClient), album_id="a")
    en = EarthNewsModifier(openalex_client=MagicMock(spec=OpenAlexClient))
    hi = ThisDayInHistoryModifier()
    for mod in (wc, im, en, hi):
        for attr in ("_recent_zones", "_recent_countries", "_recent_days", "_recent_dois", "_recent_keys"):
            assert not hasattr(mod, attr)


@pytest.mark.asyncio
async def test_pinned_nickname_store_scans_beyond_7_days_and_prunes_stale_date_keys() -> None:
    """PinnedNicknameStore.get_summary prunes past date:* keys and surfaces far-future pins; clear(all) wipes all."""
    fake_redis = fakeredis.aioredis.FakeRedis()
    store = PinnedNicknameStore(fake_redis)
    today = date(2026, 12, 28)
    past_day = date(2026, 12, 20)
    far_day = date(2027, 1, 20)

    await store.pin_for_date(past_day, "старое")
    await store.pin_for_date(far_day, "будущее")
    await store.pin_next("следующее")

    summary = await store.get_summary(today)
    assert summary == {"next": "следующее", "2027-01-20": "будущее"}
    # Past key must have been pruned from Redis
    assert await store.get_for_date(past_day) is None

    deleted = await store.clear(scope="all", today=today)
    assert deleted == 2
    assert await store.get_summary(today) == {}


def test_daily_planner_exponential_renewal_probability_exact_formula() -> None:
    """Effective probability follows exact parameter-free `p_m * (1 - exp(-p_m * d_m))`; weight stays constant."""
    policy = DigestModifierPolicy(weight=2, probability=0.6)
    p = 0.6

    assert policy.weight == 2
    assert effective_probability("immich_memory", policy, recent_sets=()) == pytest.approx(p)
    p_d1 = effective_probability("immich_memory", policy, recent_sets=(frozenset({"immich_memory"}),))
    p_d2 = effective_probability(
        "immich_memory",
        policy,
        recent_sets=(frozenset({"world_city"}), frozenset({"immich_memory"})),
    )
    assert p_d1 == pytest.approx(p * (1.0 - math.exp(-p * 1)))
    assert p_d2 == pytest.approx(p * (1.0 - math.exp(-p * 2)))
    assert 0.0 < p_d1 < p_d2 < p


def test_daily_planner_weight_budget_and_probability_separation() -> None:
    """Constant integer `weight` caps per-slot heaviness while `probability` drives selection."""
    settings = DigestSettings(
        window="09:00-22:00",
        daily_count="2",
        min_gap_minutes=90,
        edge_jitter_minutes=0,
        modifiers_per_message="3",
        modifiers={
            "nickname": DigestModifierPolicy(placement=ModifierPlacement.EVERY, required=True, weight=0),
            "heavy": DigestModifierPolicy(placement=ModifierPlacement.ANY, weight=3, probability=1.0, max_per_day=2),
            "light": DigestModifierPolicy(placement=ModifierPlacement.ANY, weight=1, probability=0.2, max_per_day=2),
        },
        space_path="data/nicknames_space.npz",
        taste_count=5,
        explore_count=5,
        history_context_days=7,
    )
    plan = build_daily_plan(
        plan_date=date(2026, 12, 29),
        tz=ZoneInfo("Europe/Moscow"),
        settings=settings,
        registered_ids=frozenset({"nickname", "heavy", "light"}),
    )
    assert len(plan.entries) == 2
    for entry in plan.entries:
        total_weight = sum(settings.modifiers[m].weight for m in entry.modifier_ids)
        assert total_weight <= 3
        assert "nickname" in entry.modifier_ids


@pytest.mark.asyncio
async def test_digest_service_fails_fast_when_dag_produces_zero_briefs(
    db_manager: DatabaseManager,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    """Empty COMPOSER_BRIEFS raises DigestGenerationError immediately with zero LLM calls."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "composer.md").write_text("Composer prompt", encoding="utf-8")

    llm_mock = MagicMock()
    llm_mock.complete = AsyncMock()
    reg = ModifierRegistry([NotesModifier()])
    service = DigestService(
        session_factory=db_manager.session_factory,
        llm_client=llm_mock,
        prompt_loader=PromptLoader(prompts_dir),
        delivery=MagicMock(),
        settings=test_settings,
        registry=reg,
        subagent_runner=MagicMock(spec=SubagentRunner),
    )
    with pytest.raises(DigestGenerationError, match="не сформировал данные"):
        await service.generate_test_digest(
            1,
            modifier_ids=("notes",),
        )
    llm_mock.complete.assert_not_called()


@pytest.mark.asyncio
async def test_museum_client_walks_commons_categories_filters_junk_and_downloads_full_frame() -> None:
    """MuseumClient performs random walk on Wikimedia Commons, skips junk subcats, balances Russia/World, and never crops."""
    jpg_a = _make_synthetic_jpeg("h_grad")
    jpg_b = _make_synthetic_jpeg("checker")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "SunshineBot" in request.headers.get("User-Agent", "")
        if "list=categorymembers" in url:
            if "Permogorsk" in url:
                return httpx.Response(200, json={"query": {"categorymembers": []}})
            return httpx.Response(
                200,
                json={
                    "query": {
                        "categorymembers": [
                            {"pageid": 1, "ns": 14, "title": "Category:Russian folk art by year"},
                            {"pageid": 2, "ns": 14, "title": "Category:SVG logos of folk art"},
                            {"pageid": 3, "ns": 14, "title": "Category:Permogorsk painting"},
                        ]
                    }
                },
            )
        if "generator=categorymembers" in url:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": [
                            {
                                "pageid": 1001,
                                "title": "File:Tiny_icon.png",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/tiny.png",
                                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Tiny_icon.png",
                                        "width": 120,
                                        "height": 120,
                                        "mime": "image/png",
                                    }
                                ],
                            },
                            {
                                "pageid": 1002,
                                "title": "File:Permogorsk_distaff_1.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/perm_1_full.jpg",
                                        "thumburl": "https://upload.wikimedia.org/perm_1_1280.jpg",
                                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Permogorsk_distaff_1.jpg",
                                        "width": 1600,
                                        "height": 2000,
                                        "mime": "image/jpeg",
                                        "extmetadata": {
                                            "ObjectName": {"value": "Permogorsk painted distaff"},
                                            "ImageDescription": {"value": "<p>Northern Dvina painted wooden distaff, 19th century.</p>"},
                                            "Institution": {"value": "Russian Museum"},
                                            "DateTimeOriginal": {"value": "1880s"},
                                        },
                                    }
                                ],
                            },
                            {
                                "pageid": 1003,
                                "title": "File:Permogorsk_distaff_2.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/perm_2_full.jpg",
                                        "thumburl": "https://upload.wikimedia.org/perm_2_1280.jpg",
                                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Permogorsk_distaff_2.jpg",
                                        "width": 1400,
                                        "height": 1800,
                                        "mime": "image/jpeg",
                                        "extmetadata": {
                                            "ImageDescription": {"value": "Detail of Sirin bird motif on white ground."},
                                        },
                                    }
                                ],
                            },
                        ]
                    }
                },
            )
        if "perm_1_1280.jpg" in url:
            return httpx.Response(200, content=jpg_a)
        if "perm_2_1280.jpg" in url:
            return httpx.Response(200, content=jpg_b)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = MuseumClient(http_client=http_client)
        discovery = await client.discover_random_object(
            region_counts={"russia": 0, "world": 10},
        )
        assert discovery.leaf_category == "Permogorsk painting"
        assert len(discovery.items) == 2
        assert all("<p>" not in item.description for item in discovery.items)
        downloaded = await client.download_discovery_images(discovery.items)
        assert len(downloaded) == 2
        for _, raw in downloaded:
            with Image.open(io.BytesIO(raw)) as parsed:
                assert parsed.size == (64, 64)


@pytest.mark.asyncio
async def test_museum_object_modifier_filters_frames_with_vlm_uses_searxng_and_tags_history() -> None:
    """MuseumObjectModifier passes all frames to VLM + SearXNG, keeps only VLM-selected frames, and records 4 history tags."""
    jpg_a = _make_synthetic_jpeg("h_grad")
    jpg_b = _make_synthetic_jpeg("checker")
    item_1 = CommonsMediaItem(
        page_id=1002,
        title="Permogorsk painted distaff",
        image_url="https://upload.wikimedia.org/perm_1_1280.jpg",
        page_url="https://commons.wikimedia.org/wiki/File:Permogorsk_distaff_1.jpg",
        description="Northern Dvina painted wooden distaff, 19th century.",
        artist="",
        date_display="1880s",
        institution="Russian Museum",
        credit="",
        license_name="CC0",
    )
    item_2 = CommonsMediaItem(
        page_id=1003,
        title="Museum plaque text",
        image_url="https://upload.wikimedia.org/perm_2_1280.jpg",
        page_url="https://commons.wikimedia.org/wiki/File:Permogorsk_distaff_2.jpg",
        description="Information sign.",
        artist="",
        date_display="",
        institution="",
        credit="",
        license_name="CC0",
    )
    mock_client = MagicMock(spec=MuseumClient)
    mock_client.discover_random_object = AsyncMock(
        return_value=MuseumDiscovery(
            unique_id="commons_cat:Permogorsk painting",
            region_bucket="russia",
            root_category="Russian folk art",
            leaf_category="Permogorsk painting",
            category_path=("Russian folk art", "Permogorsk painting"),
            category_url="https://commons.wikimedia.org/wiki/Category:Permogorsk_painting",
            items=(item_1, item_2),
        )
    )
    mock_client.download_discovery_images = AsyncMock(return_value=((item_1, jpg_a), (item_2, jpg_b)))
    mock_searxng = MagicMock(spec=SearxngClient)

    subagent_mock = MagicMock(spec=SubagentRunner)
    subagent_mock.run = AsyncMock(
        return_value=MuseumObjectSubagentOutput(
            title_ru="Пермогорская роспись на северодвинской прялке",
            brief_summary=(
                "Расписная деревянная прялка XIX века с берегов Северной Двины: тонкий графичный контур, "
                "белый фон и ало-зелёные побеги с птицей Сирин. Промысел сложился в деревнях Пермогорья."
            ),
            details_title="Русский Север · пермогорская роспись",
            details_paragraphs=(
                "Пермогорская роспись появилась в деревнях по берегам Северной Двины в Архангельской губернии.",
                "По белому грунту пером и тонкой кистью выводили вьющиеся стебли, ягоды и сказочную птицу Сирин.",
            ),
            selected_photo_indices=(1,),
            photo_captions=(
                PhotoCaption(photo_index=1, caption="Лопасть прялки с растительным орнаментом на белом фоне"),
            ),
            source_label="",
            source_url="",
        )
    )
    ctx = PipelineContext(
        slot_id="morning",
        slot_label="Утренний",
        reference_local_dt=datetime(2027, 1, 1, 9, 0),
        bus=ArtifactBus(),
        subagent=subagent_mock,
        history=build_digest_history(()),
        session_factory=MagicMock(),
    )
    mod = MuseumObjectModifier(museum_client=mock_client, searxng_client=mock_searxng)
    await mod.run(ctx)

    call_args = subagent_mock.run.call_args
    assert call_args is not None
    spec_arg = call_args.args[0]
    assert any(tool.name == "search_web" for tool in spec_arg.tools)
    assert len(call_args.kwargs["labeled_images"]) == 2
    assert "Permogorsk painting" in call_args.kwargs["user_prompt"]

    # VLM kept only frame 1 (filtered out plaque frame 2)
    assets = ctx.bus.get(MEDIA_ASSETS)
    assert len(assets) == 1
    assert assets[0].asset_id == "commons:1002"
    assert "прялки" in assets[0].caption

    sections = ctx.bus.get(RICH_SECTIONS)
    assert len(sections) == 1
    assert sections[0].section_id == "museum_object"
    assert isinstance(sections[0].blocks[1], InputRichBlockDetails)

    tags = ctx.bus.get(HISTORY_TAGS)
    assert HistoryTag(modifier_id="museum_object", key="museum_object_id", value="commons:1002") in tags
    assert HistoryTag(modifier_id="museum_object", key="museum_leaf_category", value="Permogorsk painting") in tags
    assert HistoryTag(modifier_id="museum_object", key="museum_root_category", value="Russian folk art") in tags
    assert HistoryTag(modifier_id="museum_object", key="museum_region_bucket", value="russia") in tags


@pytest.mark.asyncio
async def test_reroll_remaining_plan_respects_max_per_day_from_past_slots() -> None:
    """Mid-day reroll accounts for modifiers already used in past slots when enforcing max_per_day."""
    fake_redis = fakeredis.aioredis.FakeRedis()
    tz = ZoneInfo("Europe/Moscow")
    store = DailyPlanStore(fake_redis, tz=tz)
    plan_day = date(2026, 12, 31)
    settings = DigestSettings(
        window="09:00-22:00",
        daily_count="4",
        min_gap_minutes=90,
        edge_jitter_minutes=0,
        modifiers_per_message="1",
        modifiers={
            "nickname": DigestModifierPolicy(placement=ModifierPlacement.EVERY, required=True, weight=0),
            "weather_today": DigestModifierPolicy(placement=ModifierPlacement.FIRST, required=True, weight=1),
            "weather_tomorrow": DigestModifierPolicy(placement=ModifierPlacement.LAST, required=True, weight=1),
            "used_opt": DigestModifierPolicy(placement=ModifierPlacement.ANY, weight=1, probability=1.0, max_per_day=1),
            "fresh_opt": DigestModifierPolicy(placement=ModifierPlacement.ANY, weight=1, probability=0.5, max_per_day=1),
        },
        space_path="data/nicknames_space.npz",
        taste_count=5,
        explore_count=5,
        history_context_days=7,
    )
    existing = build_daily_plan(
        plan_date=plan_day,
        tz=tz,
        settings=settings,
        registered_ids=frozenset(settings.modifiers.keys()),
    )
    # Force past entry at 12:00 to contain used_opt
    forced_past = type(existing)(
        plan_date=plan_day,
        entries=(
            type(existing.entries[0])(
                index=0,
                run_at=datetime(2026, 12, 31, 9, 0, tzinfo=tz),
                modifier_ids=("nickname", "weather_today"),
            ),
            type(existing.entries[0])(
                index=1,
                run_at=datetime(2026, 12, 31, 12, 0, tzinfo=tz),
                modifier_ids=("nickname", "used_opt"),
            ),
        ),
    )
    await store.save_plan(forced_past)

    updated = await store.reroll_remaining_plan(
        now_local=datetime(2026, 12, 31, 14, 0, tzinfo=tz),
        settings=settings,
        registered_ids=frozenset(settings.modifiers.keys()),
    )
    future_mods = [m for entry in updated.entries[2:] for m in entry.modifier_ids]
    assert "used_opt" not in future_mods
    assert "fresh_opt" in future_mods


@pytest.mark.asyncio
async def test_reaction_protects_favorite_nickname_and_rates_new_word(
    db_manager: DatabaseManager,
    test_lexicon: LexiconRegistry,
) -> None:
    """Whole-digest reactions live strictly in daily_digests.reaction (-1/0/1) and never touch word_overrides."""
    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        partner = await user_repo.create(
            telegram_id=9101,
            username="arina_protect",
            full_name="Арина",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        repo = SunshineRepository(session)
        await repo.upsert_word_override(
            word="малыш",
            status=WordOverrideStatus.FAVORITE,
            gender="masc",
            lemma="малыш",
        )

        fav_digest = await repo.create_digest(
            slot_id="plan_2",
            html_text="Привет, малыш! Сегодня про Оберри.",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "малыш"),
                ("nickname", "display_word", "малыш"),
                ("nickname", "word_source", "favorite"),
            ),
        )
        new_digest = await repo.create_digest(
            slot_id="plan_1",
            html_text="Привет, лучик!",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "лучик"),
                ("nickname", "display_word", "лучик"),
                ("nickname", "word_source", "explore"),
            ),
        )
        await session.commit()

        mock_responder = MagicMock(spec=Responder)
        mock_responder.l10n = test_lexicon.get("ru")
        mock_responder.l10n_for.return_value = test_lexicon.get("ru")
        mock_responder.show_screen = AsyncMock()
        mock_responder.edit_reply_markup = AsyncMock()

        # Reacting MEH (-1) records daily_digests.reaction == -1 and keeps малыш favorite in word_overrides
        await cb_digest_reaction(
            MagicMock(),
            DigestReactCb(digest_id=fav_digest.id, reaction="meh"),
            session=session,
            user=partner,
            responder=mock_responder,
        )
        saved_fav = await repo.get_digest_by_id(fav_digest.id)
        assert saved_fav is not None
        assert saved_fav.reaction == int(DigestReaction.MEH)
        malysh_entry = await repo.get_word_override("малыш")
        assert malysh_entry is not None
        assert malysh_entry.status == WordOverrideStatus.FAVORITE.value

        # Reacting LIKE (+1) records daily_digests.reaction == 1 and never writes into word_overrides
        await cb_digest_reaction(
            MagicMock(),
            DigestReactCb(digest_id=new_digest.id, reaction="like"),
            session=session,
            user=partner,
            responder=mock_responder,
        )
        saved_new = await repo.get_digest_by_id(new_digest.id)
        assert saved_new is not None
        assert saved_new.reaction == int(DigestReaction.LIKE)
        assert await repo.get_word_override("лучик") is None

        # Verify intuitive inverted button order: 👎 (meh) -> 😐 (ok) -> ❤️ (like)
        kb = digest_reaction_kb(test_lexicon.get("ru"), digest_id=fav_digest.id)
        row = kb.inline_keyboard[0]
        assert [btn.text for btn in row] == ["👎", "😐", "❤️"]
        assert [btn.callback_data for btn in row] == [
            f"dr:{fav_digest.id}:meh",
            f"dr:{fav_digest.id}:ok",
            f"dr:{fav_digest.id}:like",
        ]


def test_bayesian_history_scores_and_adaptive_planner_probabilities() -> None:
    """build_digest_history computes universal feedback_score/feedback_multiplier across modifiers and params."""
    feats_museum = build_recipe_features(
        modifier_ids=("museum_object", "nickname"),
        history_tags=(
            HistoryTag(modifier_id="museum_object", key="museum_root_category", value="Russian folk art"),
            HistoryTag(modifier_id="museum_object", key="museum_region_bucket", value="russia"),
        ),
    )
    feats_city = build_recipe_features(
        modifier_ids=("world_city", "nickname"),
        history_tags=(),
    )
    digests = [
        (1, feats_museum, int(DigestReaction.LIKE)),
        (2, feats_museum, int(DigestReaction.LIKE)),
        (3, feats_museum, int(DigestReaction.LIKE)),
        (4, feats_city, int(DigestReaction.MEH)),
        (5, feats_city, int(DigestReaction.MEH)),
        (6, feats_city, int(DigestReaction.MEH)),
    ]
    rows = [
        (did, m, k, v, rx)
        for did, feats, rx in digests
        for m, k, v in feats
    ]
    history = build_digest_history(rows)
    assert feedback_score((1, 1, 1)) == pytest.approx(3.0 / 8.0)
    assert feedback_multiplier((1, 1, 1)) == pytest.approx(2.0 ** (3.0 / 8.0))

    # 3 likes / (3 + 5) = +0.375 -> 2^0.375; 3 mehs -> 2^-0.375
    assert history.modifier_multipliers["museum_object"] == pytest.approx(2.0 ** (3.0 / 8.0))
    assert history.modifier_multipliers["world_city"] == pytest.approx(2.0 ** (-3.0 / 8.0))
    assert history.multipliers_for("museum_root_category")["Russian folk art"] == pytest.approx(2.0 ** (3.0 / 8.0))
    assert history.multipliers_for("museum_region_bucket")["russia"] == pytest.approx(2.0 ** (3.0 / 8.0))

    policy = DigestModifierPolicy(probability=0.5, max_per_day=1)
    p_neutral = effective_probability("world_city", policy, recent_sets=())
    p_boosted = effective_probability(
        "museum_object",
        policy,
        recent_sets=(),
        modifier_multipliers=history.modifier_multipliers,
    )
    p_dampened = effective_probability(
        "world_city",
        policy,
        recent_sets=(),
        modifier_multipliers=history.modifier_multipliers,
    )
    assert p_boosted > p_neutral > p_dampened > 0.05


def test_museum_score_weighted_root_selection() -> None:
    """pick_balanced_root favors higher-multiplier roots while keeping exploration alive."""
    roots = ("Russian folk art", "Ceramics")
    mults = {"Russian folk art": 2.0 ** 0.8, "Ceramics": 2.0 ** -0.8}
    picks = [
        pick_balanced_root(roots, root_counts={}, root_multipliers=mults)
        for _ in range(300)
    ]
    assert picks.count("Russian folk art") > picks.count("Ceramics")
    assert picks.count("Ceramics") > 0



def test_commit76_greeting_capitalization_and_persistent_reaction_kb(
    test_lexicon: LexiconRegistry,
) -> None:
    """Greeting first letter is deterministically capitalized; prod reaction keyboards omit stale nav."""
    composed = ComposedDigest(
        greeting="привет, мой ночник, надеюсь, день начался хорошо.",
        blocks=(ComposedBlock(text="Текст блока."),),
        closing="Обнимаю тебя.",
    )
    rendered_html = render_composed_digest_html(composed)
    assert rendered_html.startswith("Привет, мой ночник")
    rich = build_rich_digest(composed, sections=())
    assert rich.blocks is not None
    first_block = rich.blocks[0]
    assert isinstance(first_block, InputRichBlockParagraph)
    assert str(first_block.text).startswith("Привет, мой ночник")

    l10n = test_lexicon.get("ru")
    react_kb = digest_reaction_kb(l10n, digest_id=42, is_admin=True)
    assert len(react_kb.inline_keyboard) == 1
    assert [btn.text for btn in react_kb.inline_keyboard[0]] == ["👎", "😐", "❤️"]

    badge_kb = post_reaction_kb(l10n, is_admin=True, reaction_badge="❤️ · Арина")
    assert len(badge_kb.inline_keyboard) == 1
    assert badge_kb.inline_keyboard[0][0].text == "❤️ · Арина"


def test_commit76_museum_blocklist_and_weighted_category_pick() -> None:
    """Gloomy/religious subcategories are blocked and weighted subcategory selection honors multipliers."""
    assert not _is_clean_subcategory("Crucifixions in Russia")
    assert not _is_clean_subcategory("Funerary monuments")
    assert not _is_clean_subcategory("Liturgical vessels")
    assert _is_clean_subcategory("Russian painted wooden toys")

    hits = sum(
        1
        for _ in range(400)
        if pick_weighted_category(
            ("Painted toys", "Plain boxes"),
            category_multipliers={"Painted toys": 2.0, "Plain boxes": 0.5},
        )
        == "Painted toys"
    )
    assert hits > 270


@pytest.mark.asyncio
async def test_commit76_museum_curator_reject_rerolls_and_records_category_path() -> None:
    """When VLM curator rejects a gloomy exhibit, MuseumObjectModifier excludes it, rerolls, and logs path."""
    good_img = io.BytesIO()
    Image.new("RGB", (640, 480), color=(210, 140, 90)).save(good_img, format="JPEG")
    img_bytes = good_img.getvalue()

    bad_item = CommonsMediaItem(
        page_id=9001,
        title="Carved oak cabinet with Crucifixion",
        image_url="https://upload.wikimedia.org/bad.jpg",
        page_url="https://commons.wikimedia.org/wiki/File:Bad.jpg",
        description="Cabinet with crucifixion scene",
        artist="",
        date_display="17th century",
        institution="Tsaritsyno",
        credit="",
        license_name="CC BY-SA",
    )
    good_item = CommonsMediaItem(
        page_id=9002,
        title="Painted wooden horse toy",
        image_url="https://upload.wikimedia.org/good.jpg",
        page_url="https://commons.wikimedia.org/wiki/File:Good.jpg",
        description="Folk painted wooden toy",
        artist="",
        date_display="19th century",
        institution="Russian Museum",
        credit="",
        license_name="CC BY-SA",
    )
    bad_disc = MuseumDiscovery(
        unique_id="commons_cat:Bad_Cabinet",
        region_bucket="russia",
        root_category="Russian folk art",
        leaf_category="Bad_Cabinet",
        category_path=("Russian folk art", "Carved cabinets", "Bad_Cabinet"),
        category_url="https://commons.wikimedia.org/wiki/Category:Bad_Cabinet",
        items=(bad_item,),
    )
    good_disc = MuseumDiscovery(
        unique_id="commons_cat:Painted_Toys",
        region_bucket="russia",
        root_category="Russian folk art",
        leaf_category="Painted_Toys",
        category_path=("Russian folk art", "Wooden toys", "Painted_Toys"),
        category_url="https://commons.wikimedia.org/wiki/Category:Painted_Toys",
        items=(good_item,),
    )

    mock_museum = MagicMock(spec=MuseumClient)
    mock_museum.discover_random_object = AsyncMock(side_effect=[bad_disc, good_disc])
    mock_museum.download_discovery_images = AsyncMock(
        side_effect=[((bad_item, img_bytes),), ((good_item, img_bytes),)]
    )

    mock_subagent = MagicMock(spec=SubagentRunner)
    mock_subagent.run = AsyncMock(
        side_effect=[
            MuseumObjectSubagentOutput(reject_reason="религиозный мрачный сюжет"),
            MuseumObjectSubagentOutput(
                title_ru="Расписной деревянный конёк",
                brief_summary="Небольшая народная игрушка с цветочной росписью и ярким орнаментом из коллекции музея.",
                details_title="Русский Север, XIX век",
                details_paragraphs=(
                    "Конька вырезали из мягкой древесины и расписывали вручную растительными узорами.",
                    "На боках хорошо видны мелкие цветочные завитки и тёплая охра.",
                ),
                selected_photo_indices=(1,),
                photo_captions=(PhotoCaption(photo_index=1, caption="Расписной деревянный конёк"),),
            ),
        ]
    )

    bus = ArtifactBus()
    ctx = PipelineContext(
        slot_id="morning",
        slot_label="Утренний",
        reference_local_dt=datetime(2027, 1, 2, 9, 0),
        bus=bus,
        subagent=mock_subagent,
        history=build_digest_history(()),
        session_factory=MagicMock(),
        is_dry_run=True,
    )
    mod = MuseumObjectModifier(museum_client=mock_museum)
    await mod.run(ctx)

    assert mock_museum.discover_random_object.await_count == 2
    second_call = mock_museum.discover_random_object.await_args_list[1].kwargs
    assert "Bad_Cabinet" in second_call["excluded_categories"]
    assert "commons:9001" in second_call["excluded_ids"]
    node_tags = [
        tag.value for tag in bus.get(HISTORY_TAGS) if tag.key == "museum_category_node"
    ]
    assert node_tags == ["Russian folk art", "Wooden toys", "Painted_Toys"]
