"""Combat-grade unit tests for v3.0 unified Modifier DAG, Rich Messages, SubagentRunner, and Test Checklist UI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.types import (
    InputRichBlockDetails,
    InputRichBlockMap,
    InputRichBlockParagraph,
    InputRichBlockPhoto,
    InputRichBlockSlideshow,
    InputRichBlockTable,
    RichTextBold,
    RichTextItalic,
    RichTextSpoiler,
    RichTextUrl,
)
from pydantic import BaseModel, Field, ValidationError

from bot_core.application.digest_service import DigestService
from bot_core.application.pipeline import (
    COMPOSER_BRIEFS,
    ArtifactBus,
    ArtifactKey,
    ArtifactPayload,
    ArtifactTypeError,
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
    WeatherReport,
    build_details_block,
    build_map_block,
    build_photo_or_slideshow_block,
    build_rich_digest,
    build_weather_table_block,
    html_to_rich_text,
    parse_digest_history,
    resolve_dag_layers,
    run_modifier_dag,
    serialize_run_metadata,
    strip_section_markers,
)
from bot_core.application.pipeline.artifacts import HistoryTag
from bot_core.config.settings import DigestSettings, DigestSlotSettings
from bot_core.domain.exceptions import BotCoreError
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    JsonValue,
    LlmResponse,
    LlmToolCall,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.callbacks import TestBuilderCb as BuilderCb
from bot_core.presentation.handlers.sunshine import (
    cb_test_builder_random,
    cb_test_builder_run,
    cb_test_builder_toggle,
)
from bot_core.presentation.keyboards.sunshine_kb import test_builder_kb as make_builder_kb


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
        history=parse_digest_history([]),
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

    table_block = build_weather_table_block(
        (
            WeatherReport(
                label="МГУ",
                role="current",
                temp_c=-2,
                temp_min_c=None,
                temp_max_c=None,
                feels_like_c=-6,
                description="снег",
                climate_mean_c=-6.0,
                anomaly_c=4.0,
                is_forecast=False,
            ),
        ),
        caption="Погода сегодня",
    )
    assert isinstance(table_block, InputRichBlockTable)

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
        )
    )
    assert isinstance(carousel, InputRichBlockSlideshow)

    details = build_details_block(
        summary="Подробнее о статье",
        paragraphs=("Методы: спутниковая альтиметрия.", "Вывод: ускорение таяния на 12%."),
    )
    assert isinstance(details, InputRichBlockDetails)

    sections = (
        RichSection(section_id="weather_table", title="Сводка погоды", blocks=(table_block,)),
        RichSection(section_id="world_city", title="Точка на карте", blocks=(map_block,)),
        RichSection(section_id="unplaced_details", title="Подробнее", blocks=(details,)),
    )
    composer_text = (
        "<b>Доброе утро!</b>\n\n"
        "[[section:weather_table]]\n\n"
        "А теперь перенесёмся в Рейкьявик.\n\n"
        "[[section:world_city]]\n\n"
        "[[section:nonexistent_id]]"
    )
    rich_msg = build_rich_digest(composer_text, sections)
    block_types = [type(b) for b in rich_msg.blocks]
    assert block_types == [
        InputRichBlockParagraph,
        InputRichBlockTable,
        InputRichBlockParagraph,
        InputRichBlockMap,
        InputRichBlockDetails,
    ]
    plain = strip_section_markers(composer_text)
    assert "[[section:" not in plain
    assert "Рейкьявик" in plain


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
        use_web_search: bool = False,
        use_knowledge: bool = False,
    ) -> LlmResponse:
        _ = (messages, tools, use_web_search, use_knowledge)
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
    """serialize_run_metadata + parse_digest_history roundtrip cleanly; duplicate slot IDs fail."""
    blob = serialize_run_metadata(
        modifier_ids=("saved_places", "world_city"),
        history_tags=(
            HistoryTag(modifier_id="world_city", key="world_city_country", value="IS"),
            HistoryTag(modifier_id="immich_memory", key="immich_asset_id", value="img-42"),
        ),
    )
    hist: DigestHistory = parse_digest_history([blob])
    assert hist.recent_modifier_sets == (frozenset({"saved_places", "world_city"}),)
    assert hist.values_for("world_city_country") == frozenset({"IS"})
    assert hist.values_for("immich_asset_id") == frozenset({"img-42"})

    with pytest.raises(ValidationError, match="duplicate"):
        DigestSettings(
            space_path="data/space.npz",
            taste_count=15,
            explore_count=15,
            history_context_days=14,
            slots=(
                DigestSlotSettings(id="dup", label="A", hour=9, minute=0),
                DigestSlotSettings(id="dup", label="B", hour=20, minute=0),
            ),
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
        user=admin_user,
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
            trace=MagicMock(elapsed_sec=1, steps=(), shortlist_batches=()),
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
