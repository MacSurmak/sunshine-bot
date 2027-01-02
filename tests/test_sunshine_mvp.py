"""Offline tests for sunshine-bot 2-pass digest engine, external prompts, saved places, and geo telemetry.

Responsibility:
    Verifies:
    1. Pass 1 (Author) + Pass 2 (Editor) digest loop with external `prompts/*.md`,
       `get_world_spot_weather`, step-1 `web_search` gating, invalid `base_word`
       self-correction, RAG citation stripping, and absence of empty-notes boilerplate.
    2. Fail-fast digest generation error handling when OpenWebUI is unreachable.
    3. `NoteService` with external `prompts/note_parser.md` and fail-fast LLM errors.
    4. `SavedPlace` DB auto-seeding, atomic `is_current` switching, and last-place protection.
    5. `compute_daylight_delta_minutes` astronomical sign flip across winter solstice and
       `PromptLoader` path-traversal validation.
    6. `InstantCallbackAckMiddleware` and `build_sampler_state`.

Invariants:
    - 100% offline: uses in-memory SQLite, synthetic NicknameSpace, and mock clients.

Dependencies:
    json, datetime, pathlib, unittest.mock, numpy, pytest, sqlalchemy, bot_core.*.

Extension Point:
    Add Phase 2 cartographic map & Immich photo-memory tests here.
"""

from __future__ import annotations

import asyncio
import gzip
import json
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Location, Message, TelegramObject
from pydantic import BaseModel, SecretStr

from bot_core.application.daily_planner import PlannedDigest
from bot_core.application.digest_service import (
    DigestDeliveryResult,
    DigestGenerationError,
    DigestService,
)
from bot_core.application.digest_trace import (
    ProgressCallback,
    ShortlistBatchRecord,
    TraceSnapshot,
    build_progress_body,
)
from bot_core.application.note_service import NoteService
from bot_core.application.pipeline import (
    ModifierRegistry,
    SubagentRunner,
)
from bot_core.application.pipeline.modifiers import (
    EarthNewsModifier,
    ImmichMemoryModifier,
    NicknameModifier,
    NotesModifier,
    ThisDayInHistoryModifier,
    WeatherModifier,
    build_sampler_state,
)
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    EarthScienceSubagentOutput,
    HistorySubagentOutput,
    ImmichMemorySubagentOutput,
    PhotoCaption,
    WorldCitySubagentOutput,
)
from bot_core.config.settings import Settings
from bot_core.domain.enums import UserRole
from bot_core.domain.sunshine import DigestReaction
from bot_core.domain.telegram_html import sanitize_telegram_html
from bot_core.infrastructure.clients.geo import (
    compute_daylight_delta_minutes,
    describe_kp_index,
    load_world_city_catalog,
)
from bot_core.infrastructure.clients.immich import ImmichAsset, ImmichClient
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    LlmResponse,
    LlmToolCall,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
from bot_core.infrastructure.clients.openalex import OpenAlexClient, OpenAlexPaper
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherClientError,
    WeatherSnapshot,
)
from bot_core.infrastructure.clients.searxng import SearchSnippet, SearxngClient
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    load_nickname_space,
)
from bot_core.infrastructure.prompts.loader import PromptLoader, PromptLoadError
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.callbacks import DigestReactCb, PlaceLevelCb
from bot_core.presentation.handlers.sunshine import (
    cb_digest_reaction,
    cb_note_add,
    cb_place_confirm_alias,
    cb_place_pick_level,
    msg_free_location_weather,
    msg_note_add_input,
    msg_place_add_location,
    run_admin_test_digest,
)
from bot_core.presentation.keyboards.common_kb import main_menu_kb
from bot_core.presentation.keyboards.sunshine_kb import notes_kb, weather_menu_kb
from bot_core.presentation.messaging.digest_delivery import TelegramDigestDelivery
from bot_core.presentation.messaging.screen_manager import Responder, ScreenManager
from bot_core.presentation.middlewares.callback_ack import InstantCallbackAckMiddleware
from bot_core.presentation.middlewares.db import HandlerResult, MiddlewareData
from bot_core.presentation.states import NoteAddState

_PROMPTS_DIR: Final[Path] = Path(__file__).resolve().parents[1] / "prompts"


def _build_synthetic_space(tmp_path: Path, *, count: int = 120) -> NicknameSpace:
    """Builds a minimal valid `.npz` nickname space for offline service tests."""
    rng = np.random.default_rng(7)
    words = np.array([f"word{i:03d}" for i in range(count)], dtype="<U16")
    lemmas = words.copy()
    gender = np.zeros(count, dtype=np.int8)
    number = np.zeros(count, dtype=np.int8)
    is_indecl = np.zeros(count, dtype=np.bool_)
    zipf = np.full(count, 3.5, dtype=np.float32)
    raw_e = rng.standard_normal((count, 16)).astype(np.float32)
    norms = np.linalg.norm(raw_e, axis=1, keepdims=True)
    semantic = (raw_e / np.maximum(norms, 1e-8)).astype(np.float32)
    r_k = np.full(count, 0.1, dtype=np.float32)
    b_init = rng.standard_normal(count).astype(np.float32)

    npz_path = tmp_path / "test_space.npz"
    np.savez(
        npz_path,
        words=words,
        lemmas=lemmas,
        gender=gender,
        number=number,
        is_indeclinable=is_indecl,
        zipf=zipf,
        E=semantic.astype(np.float16),
        r_k=r_k,
        b_init=b_init,
        mu=np.zeros(16, dtype=np.float32),
        w_pca=np.eye(16, dtype=np.float32),
        meta_json=np.array(
            json.dumps(
                {
                    "version": "test",
                    "instruction_template": "Instruct: test\nQuery: {word}",
                    "csls_k": 5,
                }
            )
        ),
    )
    return load_nickname_space(npz_path)


def _sample_weather(label: str, *, temp_c: int = -4) -> WeatherSnapshot:
    return WeatherSnapshot(
        label=label,
        city_name=label,
        temp_c=temp_c,
        feels_like_c=temp_c - 4,
        wind_speed_ms=6,
        wind_advice_key="breezy",
        description="снег",
        humidity_pct=82,
        pressure_hpa=1012,
        sunrise_utc=None,
        sunset_utc=None,
        daylight_hm="7 ч 12 мин",
        lat=55.7029,
        lon=37.5308,
    )


def test_strip_rag_citations_removes_brackets_cleanly() -> None:
    """Strips inline `[15]` RAG markers while keeping Telegram HTML intact."""
    raw = "<b>Morning!</b> Peru lost 59% of glacier area [15] since 1962 [2]."
    assert sanitize_telegram_html(raw) == "<b>Morning!</b> Peru lost 59% of glacier area since 1962."


def test_sanitize_telegram_html_handles_fences_markdown_and_broken_tags() -> None:
    """Sanitizes fenced HTML, Markdown bold, unsupported tags, and unclosed Telegram tags."""
    raw = (
        "```html\n"
        "<p><b>Доброе утро, лисичка!</p>"
        "<br/>На улице **-5°C** и t < 0°C [12].<br>"
        "<div><i>Хорошего дня</i></div>"
        "```"
    )
    sanitized = sanitize_telegram_html(raw)
    assert "```" not in sanitized
    assert "[12]" not in sanitized
    assert "<p>" not in sanitized
    assert "<div>" not in sanitized
    assert "<br" not in sanitized
    assert "<b>-5°C</b>" in sanitized
    assert "&lt; 0°C" in sanitized
    assert "<i>Хорошего дня</i>" in sanitized
    assert sanitized.count("<b>") == sanitized.count("</b>")


def test_default_llm_settings_use_gemma4(test_settings: Settings) -> None:
    """Default example config targets gemma4 with single-agent tool budget."""
    assert test_settings.llm.model == "gemma4"
    assert test_settings.llm.max_tool_steps >= 8


@pytest.mark.asyncio
async def test_prompt_loader_reads_repo_prompts_and_blocks_traversal() -> None:
    """PromptLoader reads all external Russian prompts and rejects path traversal."""
    loader = PromptLoader(_PROMPTS_DIR)
    agent = await loader.read("composer")
    note = await loader.read("note_parser")
    assert "submit_digest" in agent
    assert "section_id" in agent
    agent_lower = agent.lower()
    for forbidden in ("get_nickname_candidates", "погод", "одежд", "заметк", "прозвищ", "геомагнит"):
        assert forbidden not in agent_lower
    assert "save_note" in note

    with pytest.raises(PromptLoadError):
        await loader.read("../secret")


def test_geo_daylight_delta_kp_and_world_city_catalog(tmp_path: Path) -> None:
    """Verifies daylight delta sign flip, Kp text, and GeoNames catalog loading/sampling."""
    before_solstice = compute_daylight_delta_minutes(55.7029, date(2026, 12, 10))
    after_solstice = compute_daylight_delta_minutes(55.7029, date(2027, 1, 10))
    assert before_solstice < 0
    assert after_solstice > 0
    assert "магнитная буря" in describe_kp_index(5.5)

    tsv_gz = tmp_path / "world_cities.tsv.gz"
    with gzip.open(tsv_gz, "wt", encoding="utf-8") as fh:
        fh.write("2427123\tN'Djamena\tTD\t12.1067\t15.0444\t1092066\t298\n")
        fh.write("3833367\tUshuaia\tAR\t-54.8019\t-68.3030\t58045\t23\n")
    catalog = load_world_city_catalog(tsv_gz)
    assert catalog.total_cities == 2
    assert catalog.country_count == 2
    picked = catalog.pick_random_city()
    assert picked.country_code in {"TD", "AR"}


@pytest.mark.asyncio
async def test_saved_places_crud_and_atomic_current_switch(
    db_manager: DatabaseManager,
) -> None:
    """Adds DB places, auto-sets first as current, switches atomically, and deletes all including last."""
    async with db_manager.session_factory() as session:
        repo = SunshineRepository(session)
        assert await repo.list_places() == []

        first = await repo.add_place(name="Воробьёвы горы", lat=55.7029, lon=37.5308)
        second = await repo.add_place(name="Киров", query_city="Kirov,RU")
        await repo.add_place(name="Ноябрьск", query_city="Noyabrsk,RU")

        places = await repo.list_places()
        assert len(places) == 3
        assert places[0].id == first.id
        assert places[0].is_current is True
        assert sum(1 for p in places if p.is_current) == 1

        kirov = second
        switched = await repo.set_current_place(kirov.id)
        assert switched is not None
        assert switched.is_current is True

        reordered = await repo.list_places()
        assert reordered[0].id == kirov.id
        assert sum(1 for p in reordered if p.is_current) == 1

        added = await repo.add_place(name="Сочи", query_city="Sochi,RU")
        assert added.name == "Сочи"
        assert await repo.delete_place(added.id) is True

        # Delete all places including the last remaining one
        for p in await repo.list_places():
            assert await repo.delete_place(p.id) is True
        assert await repo.list_places() == []


def _make_mvp_openalex() -> OpenAlexClient:
    paper = OpenAlexPaper(
        openalex_id="W123456789",
        doi="10.1038/s41561-026-00002-y",
        doi_url="https://doi.org/10.1038/s41561-026-00002-y",
        title="Global glacier mass balance 2026",
        publication_date="2026-10-01",
        journal="Nature Geoscience",
        authors=("C. Scientist",),
        cited_by_count=15,
        oa_url="",
        abstract="Altimetry shows regional mass balance variability.",
    )
    client = MagicMock(spec=OpenAlexClient)
    client.search_papers = AsyncMock(return_value=(paper,))
    client.fetch_paper_by_doi = AsyncMock(return_value=paper)
    return client


def _make_mvp_subagent() -> SubagentRunner:
    async def _fake_run(
        spec: SubagentSpec[BaseModel],
        *,
        user_prompt: str,
        images: tuple[bytes, ...] = (),
        labeled_images: tuple[tuple[str, bytes], ...] = (),
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> BaseModel:
        _ = (user_prompt, images, labeled_images, on_step, on_llm_call)
        if spec.name == "world_city":
            return WorldCitySubagentOutput(
                russian_name="Рейкьявик",
                region_ru="Исландия",
                brief_summary="Столица Исландии на берегу залива Фахсафлоуи.",
                details_title="Подробнее о Рейкьявике",
                details_paragraphs=("Геотермальное отопление и океанический климат.",),
                source_label="",
                source_url="",
            )
        if spec.name == "nickname":
            payload = await spec.tools[0].handler({})
            cands = payload["candidates"]
            assert isinstance(cands, list)
            word = str(cands[0])
            return spec.output_schema(base_word=word, display_word=word)
        if spec.name == "immich_memory":
            return ImmichMemorySubagentOutput(
                place_title="Москва",
                day_narrative_brief="Тёплый августовский вечер в Москве.",
                notable_details=("ясное небо",),
                photo_captions=(PhotoCaption(photo_index=1, caption="Август в Москве"),),
            )
        if spec.name == "earth_science":
            if spec.tools:
                await spec.tools[0].handler({"query": "glacier"})
            return EarthScienceSubagentOutput(
                paper_doi="10.1038/s41561-026-00002-y",
                title_ru="Баланс массы ледников",
                journal="Nature Geoscience",
                publication_date="2026-10-01",
                brief_summary="Альтиметрия выявила региональную изменчивость баланса массы.",
                details_title="Методы и выводы",
                methods_paragraph="Спутниковая альтиметрия.",
                results_paragraph="Региональный разброс составил 11%.",
                conclusions_paragraph="Осадки частично компенсируют летнее таяние.",
            )
        if spec.tools:
            await spec.tools[0].handler({"query": "history event"})
        return HistorySubagentOutput(
            year=1901,
            event_key="1901_history_event",
            event_title_ru="Историческое событие дня",
            brief_summary="Знаковое географическое событие этой даты.",
            details_title="Подробнее о событии",
            details_paragraphs=("Экспедиционные записи сохранились в архиве.",),
            source_label="",
            source_url="",
        )

    runner = MagicMock(spec=SubagentRunner)
    runner.run = AsyncMock(side_effect=_fake_run)
    return runner


def _build_v3_service(
    *,
    db_manager: DatabaseManager,
    weather_client: OpenWeatherClient,
    llm_client: OpenWebUiClient,
    prompts_dir: Path,
    screen_manager: ScreenManager,
    settings: Settings,
    space: NicknameSpace,
    searxng_client: SearxngClient | None = None,
    immich_client: ImmichClient | None = None,
) -> DigestService:
    prompt_loader = PromptLoader(prompts_dir)
    registry = ModifierRegistry(
        [
            NicknameModifier(
                space=space,
                taste_count=settings.digest.taste_count,
                explore_count=settings.digest.explore_count,
                history_context_days=settings.digest.history_context_days,
            ),
            NotesModifier(),
            WeatherModifier(forecast_tomorrow=False, weather_client=weather_client),
            WeatherModifier(forecast_tomorrow=True, weather_client=weather_client),
            EarthNewsModifier(openalex_client=_make_mvp_openalex()),
            ThisDayInHistoryModifier(searxng_client=searxng_client),
        ]
    )
    if immich_client is not None:
        registry.register(
            ImmichMemoryModifier(
                immich_client=immich_client,
                album_id="alb-1",
                geocode_delay_sec=0.0,
            )
        )
    return DigestService(
        session_factory=db_manager.session_factory,
        llm_client=llm_client,
        prompt_loader=prompt_loader,
        delivery=TelegramDigestDelivery(screen_manager),
        settings=settings,
        registry=registry,
        subagent_runner=_make_mvp_subagent(),
    )


@pytest.mark.asyncio
async def test_digest_service_fails_fast_on_llm_error(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Raises DigestGenerationError without sending anything when OpenWebUI fails."""
    prompts_dir = tmp_path / "prompts_fail"
    prompts_dir.mkdir()
    (prompts_dir / "composer.md").write_text("Composer", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        await SunshineRepository(session).add_place(name="МГУ", lat=55.70, lon=37.53, is_current=True)
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("МГУ", temp_c=-4))
    mock_weather.get_air_quality = AsyncMock(return_value="1/5")

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=LlmClientError("upstream timeout"))

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.send_rich_notice = AsyncMock(return_value=None)

    service = _build_v3_service(
        db_manager=db_manager,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompts_dir=prompts_dir,
        screen_manager=mock_screen,
        settings=test_settings,
        space=space,
    )
    with pytest.raises(DigestGenerationError):
        await service.generate_test_digest(777, modifier_ids=("weather_today",))
    mock_screen.send_rich_notice.assert_not_awaited()


@pytest.mark.asyncio
async def test_note_service_parses_date_and_falls_back_cleanly(
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """NoteService persists LLM-parsed date/time and falls back to raw text on error."""
    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(
        return_value=LlmResponse(
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                LlmToolCall(
                    call_id="c1",
                    name="save_note",
                    arguments={
                        "summary": "Предзащита курсовой",
                        "event_date": "2026-12-17",
                        "event_time": "14:30",
                    },
                    raw_arguments="{}",
                ),
            ),
        )
    )
    service = NoteService(
        llm_client=mock_llm,
        prompt_loader=PromptLoader(_PROMPTS_DIR),
        settings=test_settings,
    )

    async with db_manager.session_factory() as session:
        note = await service.create_note_from_text(
            session=session,
            author_telegram_id=100,
            raw_text="завтра 14:30 предзащита курсовой",
        )
        assert note.summary == "Предзащита курсовой"
        assert note.event_date == date(2026, 12, 17)
        assert note.event_time == time(14, 30)
        assert note.expires_at is not None

        # Undated note receives a finite 3-day TTL and expires cleanly from relevant notes
        mock_llm.complete = AsyncMock(
            return_value=LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="c2",
                        name="save_note",
                        arguments={
                            "summary": "Купить чай",
                            "event_date": None,
                            "event_time": None,
                        },
                        raw_arguments="{}",
                    ),
                ),
            )
        )
        undated_note = await service.create_note_from_text(
            session=session,
            author_telegram_id=100,
            raw_text="купить чай",
        )
        assert undated_note.summary == "Купить чай"
        assert undated_note.event_date is None
        assert undated_note.expires_at is not None

        repo = SunshineRepository(session)
        still_active = await repo.list_relevant_notes(
            ref_date=date(2026, 12, 16),
            now_utc=undated_note.expires_at - timedelta(hours=1),
        )
        assert any(n.id == undated_note.id for n in still_active)
        after_expiry = await repo.list_relevant_notes(
            ref_date=date(2026, 12, 20),
            now_utc=undated_note.expires_at + timedelta(seconds=1),
        )
        assert all(n.id != undated_note.id for n in after_expiry)

        # Fail-fast on LLM failure (zero silent fallback)
        mock_llm.complete = AsyncMock(side_effect=LlmClientError("offline"))
        with pytest.raises(LlmClientError):
            await service.create_note_from_text(
                session=session,
                author_telegram_id=100,
                raw_text="не сохранится",
            )


@pytest.mark.asyncio
async def test_instant_callback_ack_middleware_answers_before_handler() -> None:
    """InstantCallbackAckMiddleware calls event.answer() BEFORE running the handler."""
    order: list[str] = []

    async def fake_answer() -> None:
        order.append("ack")

    async def fake_handler(event: TelegramObject, data: MiddlewareData) -> HandlerResult:
        _ = (event, data)
        order.append("handler")
        return "ok"

    cb = MagicMock(spec=CallbackQuery)
    cb.answer = AsyncMock(side_effect=fake_answer)

    mw = InstantCallbackAckMiddleware()
    result = await mw(fake_handler, cb, {})
    assert result == "ok"
    assert order == ["ack", "handler"]


@pytest.mark.asyncio
async def test_build_sampler_state_maps_reactions_and_cooldowns(
    tmp_path: Path,
    db_manager: DatabaseManager,
) -> None:
    """build_sampler_state accurately translates DB digests and cooldown words."""
    space = _build_synthetic_space(tmp_path)
    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=999,
            username="sampler_u",
            full_name="Sampler User",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        repo = SunshineRepository(session)
        d1 = await repo.create_digest(
            slot_id="morning",
            html_text="hi",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "word001"),
                ("nickname", "display_word", "word001"),
                ("nickname", "word_source", "taste"),
            ),
        )
        await repo.set_reaction(d1.id, DigestReaction.LIKE)
        d2 = await repo.create_digest(
            slot_id="morning",
            html_text="hi2",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "word002"),
                ("nickname", "display_word", "word002"),
                ("nickname", "word_source", "explore"),
            ),
        )
        await repo.set_reaction(d2.id, DigestReaction.MEH)
        d3 = await repo.create_digest(
            slot_id="morning",
            html_text="hi3",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "word004"),
                ("nickname", "display_word", "word004"),
                ("nickname", "word_source", "explore"),
            ),
        )
        await repo.set_reaction(d3.id, DigestReaction.OK)
        await session.commit()

        digest_nicknames = await repo.list_digest_nicknames_since(since_utc=datetime(2020, 1, 1, tzinfo=UTC))

    state = build_sampler_state(
        digest_nicknames=digest_nicknames,
        cooldown_words={"word003"},
        space=space,
        now_utc=datetime.now(tz=UTC),
    )
    assert len(state.likes) == 1
    assert len(state.dislikes) == 1
    assert space.word_to_index["word003"] in state.session_excluded


@pytest.mark.asyncio
async def test_digest_service_uses_native_searxng_tool_and_sends_rich_message(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Composer invokes native search_web via SearxngClient and delivers InputRichMessage."""
    prompts_dir = tmp_path / "prompts_sx"
    prompts_dir.mkdir()
    (prompts_dir / "composer.md").write_text("Composer", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        await SunshineRepository(session).add_place(name="МГУ", lat=55.70, lon=37.53, is_current=True)
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("МГУ", temp_c=-2))
    mock_weather.get_air_quality = AsyncMock(return_value="1/5")

    mock_searxng = MagicMock(spec=SearxngClient)
    mock_searxng.search = AsyncMock(
        return_value=(SearchSnippet(title="ГЗ МГУ", url="https://example.com", snippet="Факт о МГУ"),)
    )

    step = {"n": 0}
    seen_tool_names: list[str] = []

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
    ) -> LlmResponse:
        if tools is not None:
            for tool_def in tools:
                fn_block = tool_def.get("function")
                if isinstance(fn_block, dict):
                    fn_name = fn_block.get("name")
                    if isinstance(fn_name, str):
                        seen_tool_names.append(fn_name)
        _ = messages
        step["n"] += 1
        return LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    "c1",
                    "submit_digest",
                    {
                        "greeting": "Доброе утро, <b>солнышко</b>!",
                        "blocks": [
                            {
                                "text": "В Москве сегодня -2°C, воздух чистый и спокойный.",
                                "section_id": "this_day_in_history",
                            }
                        ],
                        "closing": "Хорошего тебе дня!",
                    },
                    "{}",
                ),
            ),
            finish_reason="tool_calls",
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.send_rich_notice = AsyncMock(return_value=MagicMock(message_id=701))

    service = _build_v3_service(
        db_manager=db_manager,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompts_dir=prompts_dir,
        screen_manager=mock_screen,
        settings=test_settings,
        space=space,
        searxng_client=mock_searxng,
    )
    res = await service.generate_test_digest(
        777,
        modifier_ids=("nickname", "weather_today", "this_day_in_history"),
    )
    assert res.digest_id is None
    assert "search_web" not in seen_tool_names
    assert res.base_word != ""
    assert set(seen_tool_names) == {"submit_digest"}
    mock_searxng.search.assert_awaited_once()
    mock_screen.send_rich_notice.assert_awaited_once()


@pytest.mark.asyncio
async def test_place_add_via_telegram_location_pin(
    db_manager: DatabaseManager,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies admin can add a saved place by sending a Telegram location pin."""
    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=1001,
            username="admin_loc",
            full_name="Admin Loc",
            role=UserRole.ADMIN,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

        mock_weather = MagicMock(spec=OpenWeatherClient)
        mock_weather.get_by_coords = AsyncMock(
            return_value=WeatherSnapshot(
                label="",
                city_name="Москва",
                temp_c=1,
                feels_like_c=-2,
                description="небольшой снег",
                wind_speed_ms=3,
                wind_advice_key="calm",
                humidity_pct=82,
                pressure_hpa=1013,
                sunrise_utc=None,
                sunset_utc=None,
                daylight_hm="7 ч 02 мин",
                lat=55.7029,
                lon=37.5308,
            )
        )
        mock_geocoder = MagicMock(spec=ReverseGeocoderClient)
        mock_geocoder.reverse_levels = AsyncMock(
            return_value=[
                PlaceLevel(kind="spot", label="Главное здание МГУ"),
                PlaceLevel(kind="district", label="Раменки"),
                PlaceLevel(kind="city", label="Москва"),
            ]
        )
        fsm_store: dict[str, float | str | list[dict[str, str]]] = {}

        async def _update_data(
            **kwargs: float | str | list[dict[str, str]],
        ) -> dict[str, float | str | list[dict[str, str]]]:
            fsm_store.update(kwargs)
            return dict(fsm_store)

        async def _get_data() -> dict[str, float | str | list[dict[str, str]]]:
            return dict(fsm_store)

        mock_state = MagicMock(spec=FSMContext)
        mock_state.update_data = AsyncMock(side_effect=_update_data)
        mock_state.get_data = AsyncMock(side_effect=_get_data)
        mock_state.set_state = AsyncMock()
        mock_state.clear = AsyncMock()
        mock_responder = MagicMock(spec=Responder)
        mock_responder.lang = "ru"
        mock_responder.l10n = test_lexicon.get("ru")
        mock_responder.show_screen = AsyncMock()

        mock_message = MagicMock(spec=Message)
        mock_message.location = Location(latitude=55.7029, longitude=37.5308)

        await msg_place_add_location(
            mock_message,
            mock_state,
            openweather_client=mock_weather,
            reverse_geocoder_client=mock_geocoder,
            responder=mock_responder,
        )
        await cb_place_pick_level(
            MagicMock(),
            PlaceLevelCb(idx=1),
            mock_state,
            responder=mock_responder,
        )
        await cb_place_confirm_alias(
            MagicMock(),
            mock_state,
            session=session,
            responder=mock_responder,
        )

        mock_weather.get_by_coords.assert_awaited_once_with(
            lat=55.7029,
            lon=37.5308,
            label="",
            lang="ru",
        )
        mock_state.clear.assert_awaited_once()
        places = await SunshineRepository(session).list_places()
        assert len(places) == 1
        assert places[0].name == "Раменки"
        assert places[0].lat == pytest.approx(55.7029)
        assert places[0].lon == pytest.approx(37.5308)
        assert places[0].is_current is True


@pytest.mark.asyncio
async def test_button_driven_note_add_flow(
    db_manager: DatabaseManager,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies admin can add a context note via inline button + NoteAddState without /note."""
    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        admin = await user_repo.create(
            telegram_id=1002,
            username="admin_note",
            full_name="Admin Note",
            role=UserRole.ADMIN,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

        mock_state = MagicMock(spec=FSMContext)
        mock_state.set_state = AsyncMock()
        mock_state.clear = AsyncMock()
        mock_responder = MagicMock(spec=Responder)
        mock_responder.lang = "ru"
        mock_responder.l10n = test_lexicon.get("ru")
        mock_responder.show_screen = AsyncMock()
        mock_responder.send_card = AsyncMock()

        await cb_note_add(
            MagicMock(spec=CallbackQuery),
            mock_state,
            responder=mock_responder,
        )
        mock_state.set_state.assert_awaited_once_with(NoteAddState.waiting_text)

        mock_note_service = MagicMock(spec=NoteService)
        created_note = await SunshineRepository(session).create_note(
            author_telegram_id=admin.telegram_id,
            raw_text="завтра в 14:30 предзащита",
            summary="Предзащита курсовой",
            event_date=date(2026, 12, 19),
            event_time=None,
            expires_at=None,
        )
        mock_note_service.create_note_from_text = AsyncMock(return_value=created_note)

        mock_message = MagicMock(spec=Message)
        mock_message.text = "завтра в 14:30 предзащита"
        mock_message.bot = None
        mock_message.chat = MagicMock(id=1002)
        await msg_note_add_input(
            mock_message,
            mock_state,
            session=session,
            user=admin,
            note_service=mock_note_service,
            responder=mock_responder,
        )
        mock_note_service.create_note_from_text.assert_awaited_once()
        mock_state.clear.assert_awaited_once()
        active_notes = await SunshineRepository(session).list_all_active_notes(limit=10)
        assert len(active_notes) == 1
        assert active_notes[0].summary == "Предзащита курсовой"
        mock_responder.send_card.assert_awaited_once()


def test_keyboard_button_placement_for_weather_notes_and_roles(
    test_lexicon: LexiconRegistry,
) -> None:
    """Ensures `note_add` lives strictly in `notes_kb` (never `weather_menu_kb`) and role splits hold."""
    l10n = test_lexicon.get("ru")
    weather_cbs = [
        btn.callback_data
        for row in weather_menu_kb(l10n, [], is_admin=True).inline_keyboard
        for btn in row
        if btn.callback_data is not None
    ]
    assert not any("note_add" in cb for cb in weather_cbs)

    notes_cbs = [
        btn.callback_data
        for row in notes_kb(l10n, []).inline_keyboard
        for btn in row
        if btn.callback_data is not None
    ]
    assert any("note_add" in cb for cb in notes_cbs)

    admin_main_cbs = [
        btn.callback_data
        for row in main_menu_kb(l10n, is_admin=True).inline_keyboard
        for btn in row
        if btn.callback_data is not None
    ]
    assert any("places_manage" in cb for cb in admin_main_cbs)
    assert any(":notes:" in cb for cb in admin_main_cbs)
    assert not any("test_digest" in cb for cb in admin_main_cbs)

    user_main_cbs = [
        btn.callback_data
        for row in main_menu_kb(l10n, is_admin=False).inline_keyboard
        for btn in row
        if btn.callback_data is not None
    ]
    assert not any("places_manage" in cb for cb in user_main_cbs)
    assert not any(":notes:" in cb for cb in user_main_cbs)


@pytest.mark.asyncio
async def test_free_location_pin_renders_weather_card(
    db_manager: DatabaseManager,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies sending a location pin outside FSM renders a preserved weather card."""

    async with db_manager.session_factory() as session:
        user = await UserRepository(session).create(
            telegram_id=6060,
            username="geo_pin",
            full_name="Geo Pin",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

        mock_owm = MagicMock(spec=OpenWeatherClient)
        mock_owm.get_by_coords = AsyncMock(
            return_value=WeatherSnapshot(
                label="Воробьёвы горы",
                city_name="Москва",
                temp_c=1,
                feels_like_c=-1,
                description="пасмурно",
                wind_speed_ms=2,
                wind_advice_key="calm",
                humidity_pct=71,
                pressure_hpa=1012,
                sunrise_utc=None,
                sunset_utc=None,
                daylight_hm="7 ч 01 мин",
                lat=55.7029,
                lon=37.5308,
            )
        )
        mock_geo = MagicMock(spec=ReverseGeocoderClient)
        mock_geo.reverse_levels = AsyncMock(
            return_value=[PlaceLevel(kind="spot", label="Воробьёвы горы")]
        )
        mock_responder = MagicMock(spec=Responder)
        mock_responder.lang = "ru"
        mock_responder.l10n = test_lexicon.get("ru")
        mock_responder.send_card = AsyncMock()

        msg = MagicMock(spec=Message)
        msg.location = Location(latitude=55.7029, longitude=37.5308)

        await msg_free_location_weather(
            msg,
            session=session,
            user=user,
            openweather_client=mock_owm,
            reverse_geocoder_client=mock_geo,
            responder=mock_responder,
        )
        mock_owm.get_by_coords.assert_awaited_once()
        mock_responder.send_card.assert_awaited_once()
        assert "Воробьёвы горы" in mock_responder.send_card.call_args.args[0]


@pytest.mark.asyncio
async def testrun_admin_test_digest_preserves_profiling_via_notice_and_edits_in_place(
    test_lexicon: LexiconRegistry,
) -> None:
    """Profiling log is created via send_to (never show_screen) and finalized in place."""
    admin_user = MagicMock()
    admin_user.telegram_id = 777

    status_msg = MagicMock()
    status_msg.edit_text = AsyncMock()

    responder = MagicMock()
    responder.l10n = test_lexicon.get("ru")
    responder.send_to = AsyncMock(return_value=status_msg)
    responder.show_screen = AsyncMock()

    async def fake_generate(
        telegram_id: int,
        *,
        modifier_ids: Sequence[str] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> DigestDeliveryResult:
        _ = modifier_ids
        assert telegram_id == 777
        if on_progress is not None:
            await on_progress("Собрал погоду")
            await on_progress("Модификаторы: фото Immich")
        return DigestDeliveryResult(
            digest_id=None,
            slot_id="morning",
            slot_label="Утренний",
            base_word="компас",
            display_word="Компас мой",
            word_source="explore",
            elapsed_sec=3.0,
            trace=TraceSnapshot(
                elapsed_sec=3,
                steps=(
                    "• <code>1с</code> · Собрал погоду",
                    "• <code>2с</code> · Модификаторы: фото Immich",
                ),
                shortlist_batches=(
                    ShortlistBatchRecord(
                        batch_index=1,
                        items=(("компас", "explore"), ("маяк", "taste")),
                    ),
                ),
            ),
            slot_time_label="09:00",
            modifier_ids=("weather_today",),
        )

    digest_service = MagicMock(spec=DigestService)
    digest_service.generate_test_digest = AsyncMock(side_effect=fake_generate)

    await run_admin_test_digest(
        user=admin_user,
        modifier_ids=("weather_today",),
        digest_service=digest_service,
        responder=responder,
    )

    responder.show_screen.assert_not_awaited()
    responder.send_to.assert_awaited_once()
    assert status_msg.edit_text.await_count == 3
    final_text = str(status_msg.edit_text.await_args_list[-1].args[0])
    assert "Компас мой" in final_text
    assert "Собрал погоду" in final_text
    assert "фото Immich" in final_text


@pytest.mark.asyncio
async def test_scheduled_morning_digest_broadcasts_identical_rich_message_with_immich_and_persists_tag(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Delivers one shared InputRichMessage (with embedded Immich photo) to all recipients and persists history_tags."""
    prompts_dir = tmp_path / "prompts_bcast"
    prompts_dir.mkdir()
    (prompts_dir / "composer.md").write_text("Composer", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=101,
            username="admin_u",
            full_name="Admin",
            role=UserRole.ADMIN,
            lang="ru",
            is_authorized=True,
        )
        await user_repo.create(
            telegram_id=202,
            username="arina",
            full_name="Арина",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await SunshineRepository(session).add_place(name="МГУ", lat=55.70, lon=37.53, is_current=True)
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("МГУ", temp_c=-1))
    mock_weather.get_air_quality = AsyncMock(return_value="1/5")

    mock_immich = MagicMock(spec=ImmichClient)
    mock_immich.list_album_images = AsyncMock(
        return_value=(
            ImmichAsset(
                asset_id="asset-rich-1",
                shot_date=date(2025, 8, 12),
                shot_at=datetime(2025, 8, 12, 18, 0),
                lat=55.70,
                lon=37.53,
                exif_city="Москва",
                exif_country="Россия",
                description="",
            ),
        )
    )
    mock_immich.download_photo = AsyncMock(return_value=b"\xff\xd8\xffJPEGDATA")

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = (messages, tools)
        return LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    "b1",
                    "submit_digest",
                    {
                        "greeting": "Доброе утро, <b>солнышко</b>!",
                        "blocks": [
                            {
                                "text": "В Москве сегодня -1°C, а на фото тёплый август.",
                                "section_id": "immich_memory",
                            }
                        ],
                        "closing": "Обнимаю тебя!",
                    },
                    "{}",
                ),
            ),
            finish_reason="tool_calls",
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.send_rich_notice = AsyncMock(return_value=MagicMock(message_id=555))
    mock_screen.send_notice = AsyncMock()

    service = _build_v3_service(
        db_manager=db_manager,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompts_dir=prompts_dir,
        screen_manager=mock_screen,
        settings=test_settings,
        space=space,
        immich_client=mock_immich,
    )
    planned_morning = PlannedDigest(
        index=0,
        run_at=datetime(2026, 12, 23, 9, 0, tzinfo=test_settings.tz),
        modifier_ids=("nickname", "weather_today", "notes", "immich_memory"),
    )
    await service.run_planned_digest(planned_morning)

    assert mock_screen.send_rich_notice.await_count == 2
    sent_rich = [call.kwargs["rich_message"] for call in mock_screen.send_rich_notice.await_args_list]
    assert sent_rich[0] == sent_rich[1]
    assert mock_screen.send_notice.await_count == 1
    assert mock_screen.send_notice.await_args.kwargs["chat_id"] == 101

    async with db_manager.session_factory() as session:
        digests = await SunshineRepository(session).list_recent_digests(limit=5)
        assert len(digests) == 1
        assert "[[section:" not in digests[0].html_text


def test_build_progress_body_respects_telegram_char_limit() -> None:
    """Truncates oldest progress lines so edit_text never exceeds Telegram's 4096-char limit."""
    lines = [f"• {idx}с · " + ("x" * 180) for idx in range(30)]
    body = build_progress_body("Headline", lines, max_chars=600)
    assert len(body) <= 600
    assert body.startswith("Headline")
    assert "• 29с ·" in body


@pytest.mark.asyncio
async def test_shared_digest_reaction_syncs_across_all_delivered_chats(
    db_manager: DatabaseManager,
    test_lexicon: LexiconRegistry,
) -> None:
    """When one user reacts to a shared digest, peer chats are edited in place with the actor's reaction."""
    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        admin_user = await user_repo.create(
            telegram_id=8001,
            username="admin_sync",
            full_name="Макар",
            role=UserRole.ADMIN,
            lang="ru",
            is_authorized=True,
        )
        partner_user = await user_repo.create(
            telegram_id=8002,
            username="partner_sync",
            full_name="Арина",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        repo = SunshineRepository(session)
        digest = await repo.create_digest(
            slot_id="morning",
            html_text="<b>Облако</b>, доброе утро!",
            features=(
                ("nickname", "active", "1"),
                ("nickname", "word", "облако"),
                ("nickname", "display_word", "облако"),
                ("nickname", "word_source", "explore"),
            ),
        )
        await repo.record_delivery(
            digest_id=digest.id,
            chat_id=admin_user.telegram_id,
            message_id=501,
            is_admin=True,
            lang="ru",
        )
        await repo.record_delivery(
            digest_id=digest.id,
            chat_id=partner_user.telegram_id,
            message_id=502,
            is_admin=False,
            lang="ru",
        )
        await session.commit()

        mock_responder = MagicMock(spec=Responder)
        mock_responder.l10n = test_lexicon.get("ru")
        mock_responder.l10n_for.return_value = test_lexicon.get("ru")
        mock_responder.show_screen = AsyncMock()
        mock_responder.edit_message = AsyncMock()
        mock_responder.edit_reply_markup = AsyncMock()

        await cb_digest_reaction(
            MagicMock(),
            DigestReactCb(digest_id=digest.id, reaction="like"),
            session=session,
            user=partner_user,
            responder=mock_responder,
        )

        # Both deliveries update ONLY reply_markup (never edit_message_text) to preserve Rich blocks
        mock_responder.show_screen.assert_not_awaited()
        mock_responder.edit_message.assert_not_awaited()
        assert mock_responder.edit_reply_markup.await_count == 2
        by_chat = {
            call.kwargs["chat_id"]: call.kwargs
            for call in mock_responder.edit_reply_markup.await_args_list
        }
        admin_kwargs = by_chat[8001]
        assert admin_kwargs["message_id"] == 501
        admin_buttons = [
            btn
            for row in admin_kwargs["reply_markup"].inline_keyboard
            for btn in row
        ]
        assert len(admin_buttons) == 1
        assert "Арина" in admin_buttons[0].text and "❤️" in admin_buttons[0].text
        assert admin_kwargs.get("only_if_active", False) is False
        admin_cbs = [btn.callback_data if btn.callback_data is not None else "" for btn in admin_buttons]
        assert not any(":like" in cb for cb in admin_cbs)
        assert by_chat[8002]["message_id"] == 502


@pytest.mark.asyncio
async def test_openweather_retries_transient_timeout_and_includes_exception_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenWeatherClient retries transient ReadTimeout and logs exception class on exhaustion."""
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    attempts: list[int] = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts[0] += 1
        if attempts[0] == 1:
            raise httpx.ReadTimeout("")
        return httpx.Response(
            200,
            json={
                "name": "Москва",
                "coord": {"lat": 55.70, "lon": 37.53},
                "main": {"temp": 1.2, "feels_like": -1.4, "humidity": 72, "pressure": 1012},
                "wind": {"speed": 2.1},
                "weather": [{"description": "пасмурно"}],
                "sys": {"sunrise": 1734588000, "sunset": 1734613200},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenWeatherClient(http_client=http, api_key=SecretStr("test-key"))
        snap = await client.get_by_coords(lat=55.70, lon=37.53, label="МГУ")
        assert snap.label == "МГУ"
        assert attempts[0] == 2

    def always_timeout(request: httpx.Request) -> httpx.Response:
        _ = request
        raise httpx.ReadTimeout("")

    async with httpx.AsyncClient(transport=httpx.MockTransport(always_timeout)) as http:
        client = OpenWeatherClient(http_client=http, api_key=SecretStr("test-key"))
        with pytest.raises(WeatherClientError, match="ReadTimeout"):
            await client.get_by_coords(lat=55.70, lon=37.53, label="МГУ")


@pytest.mark.asyncio
async def test_digest_service_never_substitutes_other_city_when_current_place_fails(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """When the is_current=True place fails weather fetch, current_city stays None (never substituted)."""
    prompts_dir = tmp_path / "prompts_nocurrent"
    prompts_dir.mkdir()
    (prompts_dir / "composer.md").write_text("Composer", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        await UserRepository(session).create(
            telegram_id=9090,
            username="u9090",
            full_name="U9090",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        repo = SunshineRepository(session)
        await repo.add_place(name="МГУ", lat=55.70, lon=37.53, is_current=True)
        await repo.add_place(name="Ноябрьск", lat=63.20, lon=75.45, is_current=False)
        await session.commit()

    async def fake_by_coords(
        *,
        lat: float,
        lon: float,
        label: str | None = None,
    ) -> WeatherSnapshot:
        _ = (lat, lon)
        if label == "МГУ":
            msg = "OpenWeatherMap request failed (ReadTimeout): "
            raise WeatherClientError(msg)
        return _sample_weather("Ноябрьск", temp_c=-13)

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(side_effect=fake_by_coords)
    mock_weather.get_air_quality = AsyncMock(return_value="1/5 (хороший)")

    seen_user_prompts: list[str] = []

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = tools
        seen_user_prompts.append(str(messages[1]["content"]))
        return LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    "nc1",
                    "submit_digest",
                    {
                        "greeting": "Доброе утро!",
                        "blocks": [
                            {
                                "text": "В Ноябрьске сегодня бодрые -13°C и чистый воздух.",
                                "section_id": None,
                            }
                        ],
                        "closing": "Тёплого дня!",
                    },
                    "{}",
                ),
            ),
            finish_reason="tool_calls",
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.send_rich_notice = AsyncMock(return_value=MagicMock(message_id=202))

    service = _build_v3_service(
        db_manager=db_manager,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompts_dir=prompts_dir,
        screen_manager=mock_screen,
        settings=test_settings,
        space=space,
    )
    await service.generate_test_digest(
        9090, modifier_ids=("nickname", "weather_today")
    )

    mock_weather.get_air_quality.assert_awaited_once()
    assert "Текущее местонахождение (Текущая погода на сегодня): данные временно недоступны." in seen_user_prompts[0]
    assert "Ноябрьск" in seen_user_prompts[0]
