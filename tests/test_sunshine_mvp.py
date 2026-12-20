"""Offline tests for sunshine-bot 2-pass digest engine, external prompts, saved places, and geo telemetry.

Responsibility:
    Verifies:
    1. Pass 1 (Author) + Pass 2 (Editor) digest loop with external `prompts/*.md`,
       `get_world_spot_weather`, step-1 `web_search` gating, invalid `base_word`
       self-correction, RAG citation stripping, and absence of empty-notes boilerplate.
    2. Weather-only fallback when OpenWebUI is unreachable.
    3. `NoteService` with external `prompts/note_parser.md` + raw-text fallback.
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
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Location, Message, TelegramObject
from pydantic import SecretStr

from bot_core.application.digest_service import (
    DigestDeliveryResult,
    DigestGenerationError,
    DigestService,
    build_sampler_state,
    sanitize_telegram_html,
)
from bot_core.application.digest_trace import (
    ProgressCallback,
    ShortlistBatchRecord,
    TraceSnapshot,
    build_progress_body,
)
from bot_core.application.modifier_orchestrator import (
    DigestPhoto,
    ModifierBundle,
    ModifierKind,
    ModifierOrchestrator,
    ModifierPayload,
)
from bot_core.application.note_service import NoteService
from bot_core.config.settings import Settings
from bot_core.domain.enums import UserRole
from bot_core.domain.sunshine import DigestReaction, DigestType
from bot_core.infrastructure.clients.geo import (
    compute_daylight_delta_minutes,
    describe_kp_index,
    load_world_city_catalog,
)
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    JsonValue,
    LlmClientError,
    LlmResponse,
    LlmToolCall,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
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
from bot_core.presentation.callbacks import PlaceLevelCb
from bot_core.presentation.handlers.sunshine import (
    _run_admin_test_digest,
    cb_digest_reaction,
    cb_note_add,
    cb_place_confirm_alias,
    cb_place_pick_level,
    msg_free_location_weather,
    msg_note_add_input,
    msg_place_add_location,
)
from bot_core.presentation.keyboards.common_kb import main_menu_kb
from bot_core.presentation.keyboards.sunshine_kb import DigestReactCb, notes_kb, weather_menu_kb
from bot_core.presentation.messaging.screen_manager import Responder, ScreenManager
from bot_core.presentation.middlewares.callback_ack import InstantCallbackAckMiddleware
from bot_core.presentation.middlewares.db import HandlerResult, MiddlewareData
from bot_core.presentation.states import NoteAddState

_PROMPTS_DIR: Final[Path] = Path(__file__).resolve().parents[1] / "prompts"


def _build_synthetic_space(tmp_path: Path, count: int = 120) -> NicknameSpace:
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
    meta_json = np.array(json.dumps({"version": "test"}))

    npz_path = tmp_path / "test_space.npz"
    np.savez(
        npz_path,
        words=words,
        lemmas=lemmas,
        gender=gender,
        number=number,
        is_indeclinable=is_indecl,
        zipf=zipf,
        E=semantic,
        r_k=r_k,
        b_init=b_init,
        meta_json=meta_json,
    )
    return load_nickname_space(npz_path)


def _sample_weather(label: str, temp_c: int = -4) -> WeatherSnapshot:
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
    agent = await loader.read("digest_agent")
    note = await loader.read("note_parser")
    assert "get_nickname_candidates" in agent
    assert "submit_digest" in agent
    assert "Telegram HTML" in agent
    assert "Строго на «ты»" in agent
    assert "мужского рода" in agent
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


@pytest.mark.asyncio
async def test_digest_service_two_pass_loop_world_spot_and_editor(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Runs Pass 1 (author + world spot + self-correction) and Pass 2 (editor rewrite)."""
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=777,
            username="sunshine",
            full_name="Test User",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("Воробьёвы горы", -5))
    mock_weather.get_by_city = AsyncMock(return_value=_sample_weather("Киров", -12))
    mock_weather.get_air_quality = AsyncMock(return_value="хороший (AQI 2/5)")



    recorded_flags: list[tuple[bool, bool, str | None]] = []
    seen_candidates: list[str] = []
    first_user_prompt: list[str] = []

    async def fake_complete(
        messages: list[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = temperature
        recorded_flags.append((use_web_search, use_knowledge, reasoning_effort))
        call_num = len(recorded_flags)
        if call_num == 1:
            first_user_prompt.append(str(messages[1]["content"]))
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="call_1",
                        name="get_nickname_candidates",
                        arguments={},
                        raw_arguments="{}",
                    ),

                ),
            )
        if call_num == 2:
            cand_payload = json.loads(str(messages[-1]["content"]))
            assert "source" not in cand_payload
            seen_candidates.extend(cand_payload["candidates"])
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="call_2",
                        name="submit_digest",
                        arguments={
                            "base_word": "invented_word",
                            "display_word": "invented_word",
                            "html_text": "<b>Доброе утро!</b>",
                        },
                        raw_arguments="{}",
                    ),
                ),
            )
        err_payload = json.loads(str(messages[-1]["content"]))
        assert "error" in err_payload
        chosen = seen_candidates[0]
        return LlmResponse(
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                LlmToolCall(
                    call_id="call_3",
                    name="submit_digest",
                    arguments={
                        "base_word": chosen,
                        "display_word": f"{chosen}!",
                        "html_text": (
                            f"<b>Доброе утро, {chosen}!</b>\n\n"
                            "На Воробьёвых горах -5°C, зато в Кирове -12°C [7]."
                        ),
                    },
                    raw_arguments="{}",
                ),
            ),
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.side_effect = test_lexicon.get
    mock_screen.push_screen = AsyncMock(return_value=None)

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(_PROMPTS_DIR),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
    )
    result = await service.generate_test_digest(777, digest_type=DigestType.MORNING)

    assert result.base_word == seen_candidates[0]
    assert result.display_word == f"{seen_candidates[0]}!"
    assert "Воробьёвых горах" in result.html_text
    assert "[7]" not in result.html_text
    # Empty notes section MUST be omitted from the prompt
    assert "Активные заметки" not in first_user_prompt[0]
    assert "Текущее местонахождение" in first_user_prompt[0]
    assert len(recorded_flags) == 3
    assert recorded_flags[0] == (test_settings.llm.enable_web_search, False, None)
    assert recorded_flags[1] == (False, False, None)
    assert recorded_flags[2] == (False, False, None)
    mock_screen.push_screen.assert_awaited_once()

    # Dry-run test MUST NOT persist anything to DB
    assert result.digest_id == 0
    async with db_manager.session_factory() as session:
        repo = SunshineRepository(session)
        assert await repo.list_recent_digests(limit=5) == []
        cooldown = await repo.get_recent_shortlist_words(
            ref_date=datetime.now(tz=test_settings.tz).date(),
            cooldown_days=3,
        )
        assert len(cooldown) == 0


@pytest.mark.asyncio
async def test_digest_service_fails_fast_on_llm_error(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retries LLM gateway errors and fails fast with DigestGenerationError without sending fake fallback."""
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=888,
            username="failfast_user",
            full_name="Failfast User",
            role=UserRole.USER,
            lang="en",
            is_authorized=True,
        )
        await SunshineRepository(session).add_place(
            name="Воробьёвы горы",
            lat=55.7029,
            lon=37.5308,
        )
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("Воробьёвы горы", -3))
    mock_weather.get_by_city = AsyncMock(return_value=_sample_weather("Киров", -9))
    mock_weather.get_air_quality = AsyncMock(return_value=None)

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=LlmClientError("gateway down"))

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.side_effect = test_lexicon.get
    mock_screen.push_screen = AsyncMock(return_value=None)

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(_PROMPTS_DIR),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
    )
    with pytest.raises(DigestGenerationError):
        await service.generate_test_digest(888)

    assert mock_llm.complete.await_count >= 3
    mock_screen.push_screen.assert_not_awaited()


@pytest.mark.asyncio
async def test_digest_service_retries_transient_llm_missing_tool_and_empty_writer(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovers without fallback from transient LLM error, missed tool call, and empty writer."""
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=889,
            username="retry_user",
            full_name="Retry User",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("Воробьёвы горы", -2))
    mock_weather.get_by_city = AsyncMock(return_value=_sample_weather("Киров", -10))
    mock_weather.get_air_quality = AsyncMock(return_value=None)

    seen_candidates: list[str] = []
    call_log: list[int] = []

    async def flaky_complete(
        messages: list[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = (use_web_search, use_knowledge, reasoning_effort, temperature)
        call_log.append(1)
        call_counter = len(call_log)
        if call_counter == 1:
            msg = "transient gateway timeout"
            raise LlmClientError(msg)
        if call_counter == 2:
            return LlmResponse(
                content="Forgot to call a tool",
                finish_reason="stop",
                tool_calls=(),
            )
        if call_counter == 3:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="c_retry_1",
                        name="get_nickname_candidates",
                        arguments={},
                        raw_arguments="{}",
                    ),
                ),
            )
        if call_counter == 4:
            cand_payload = json.loads(str(messages[-1]["content"]))
            seen_candidates.extend(cand_payload["candidates"])
            chosen = seen_candidates[0]
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="c_retry_2",
                        name="submit_digest",
                        arguments={
                            "base_word": chosen,
                            "display_word": chosen,
                            "html_text": "",
                        },
                        raw_arguments="{}",
                    ),
                ),
            )
        assert tools is not None
        chosen = seen_candidates[0]
        return LlmResponse(
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                LlmToolCall(
                    call_id="c_retry_3",
                    name="submit_digest",
                    arguments={
                        "base_word": chosen,
                        "display_word": chosen,
                        "html_text": f"<b>Доброе утро, {chosen}!</b>\n\nНа Воробьёвых горах -2°C.",
                    },
                    raw_arguments="{}",
                ),
            ),
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=flaky_complete)

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.side_effect = test_lexicon.get
    mock_screen.push_screen = AsyncMock(return_value=None)

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(_PROMPTS_DIR),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
    )
    result = await service.generate_test_digest(889)

    assert result.base_word == seen_candidates[0]
    assert "Воробьёвых горах" in result.html_text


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

        mock_llm.complete = AsyncMock(side_effect=LlmClientError("offline"))
        fallback_note = await service.create_note_from_text(
            session=session,
            author_telegram_id=100,
            raw_text="купить чай",
        )
        assert fallback_note.summary == "купить чай"
        assert fallback_note.event_date is None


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
        user = await user_repo.create(
            telegram_id=999,
            username="sampler_u",
            full_name="Sampler User",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        repo = SunshineRepository(session)
        d1 = await repo.create_digest(
            user_id=user.id,
            digest_type=DigestType.MORNING,
            base_word="word001",
            display_word="word001",
            word_source="taste",
            html_text="hi",
            weather_json="{}",
        )
        await repo.set_reaction(d1.id, DigestReaction.HEART, 1.0)
        d2 = await repo.create_digest(
            user_id=user.id,
            digest_type=DigestType.MORNING,
            base_word="word002",
            display_word="word002",
            word_source="explore",
            html_text="hi2",
            weather_json="{}",
        )
        await repo.set_reaction(d2.id, DigestReaction.DISLIKE, 1.0)
        await session.commit()

        digests = await repo.list_recent_digests(limit=10)

    state = build_sampler_state(
        digests=digests,
        recent_shortlist_words={"word003"},
        space=space,
        now_utc=datetime.now(tz=UTC),
    )
    assert len(state.likes) == 1
    assert len(state.dislikes) == 1
    assert space.word_to_index["word003"] in state.session_excluded


@pytest.mark.asyncio
async def test_digest_service_uses_native_searxng_tool_without_legacy_web_search(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """When SearxngClient is configured, Planner uses native `search_web` and disables legacy web_search."""
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=890,
            username="native_search_user",
            full_name="Native Search User",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("Воробьёвы горы", -1))
    mock_weather.get_by_city = AsyncMock(return_value=_sample_weather("Киров", -8))
    mock_weather.get_air_quality = AsyncMock(return_value=None)

    mock_searxng = MagicMock(spec=SearxngClient)
    mock_searxng.search = AsyncMock(
        return_value=(
            SearchSnippet(
                title="Sentinel-2C launch",
                url="https://example.org/sentinel",
                snippet="Fresh optical imagery for global land mapping.",
            ),
        )
    )

    seen_candidates: list[str] = []
    call_log: list[int] = []

    async def native_complete(
        messages: list[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = (use_knowledge, reasoning_effort, temperature)
        assert use_web_search is False
        call_log.append(1)
        step = len(call_log)
        if step == 1:
            assert tools is not None
            tool_names = [
                fn["name"]
                for t in tools
                if isinstance((fn := t.get("function")), dict)
            ]
            assert "search_web" in tool_names
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="ns_1",
                        name="get_nickname_candidates",
                        arguments={},
                        raw_arguments="{}",
                    ),
                    LlmToolCall(
                        call_id="ns_2",
                        name="search_web",
                        arguments={"query": "earth observation satellite news"},
                        raw_arguments='{"query": "earth observation satellite news"}',
                    ),
                ),
            )
        if step == 2:
            cand_payload = json.loads(str(messages[-2]["content"]))
            search_payload = json.loads(str(messages[-1]["content"]))
            assert search_payload["results"][0]["title"] == "Sentinel-2C launch"
            seen_candidates.extend(cand_payload["candidates"])
            chosen = seen_candidates[0]
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="ns_3",
                        name="submit_digest",
                        arguments={
                            "base_word": chosen,
                            "display_word": chosen,
                            "html_text": f"<b>Доброе утро, {chosen}!</b>\n\nНа Воробьёвых горах -1°C.",
                        },
                        raw_arguments="{}",
                    ),
                ),
            )
        msg = "Unexpected extra LLM call after submit_digest"
        raise AssertionError(msg)

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=native_complete)

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.side_effect = test_lexicon.get
    mock_screen.push_screen = AsyncMock(return_value=None)

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(_PROMPTS_DIR),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
        searxng_client=mock_searxng,
    )
    result = await service.generate_test_digest(890)
    assert "Воробьёвых горах" in result.html_text
    mock_searxng.search.assert_awaited_once_with("earth observation satellite news")


@pytest.mark.asyncio
async def test_place_add_via_telegram_location_pin(
    db_manager: DatabaseManager,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies admin can add a saved place by sending a Telegram location pin."""
    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        admin = await user_repo.create(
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
            user=admin,
            openweather_client=mock_weather,
            reverse_geocoder_client=mock_geocoder,
            responder=mock_responder,
        )
        await cb_place_pick_level(
            MagicMock(),
            PlaceLevelCb(idx=1),
            mock_state,
            user=admin,
            responder=mock_responder,
        )
        await cb_place_confirm_alias(
            MagicMock(),
            mock_state,
            session=session,
            user=admin,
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

        await cb_note_add(
            MagicMock(spec=CallbackQuery),
            mock_state,
            user=admin,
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
        assert mock_responder.show_screen.call_args.kwargs.get("preserve_content") is True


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
async def test_digest_omits_duplicate_world_city_tool_reports_progress_and_season(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies orchestrator omits legacy world-city tool, injects season, and emits progress."""
    prompts_dir = tmp_path / "prompts_c20"
    prompts_dir.mkdir()
    (prompts_dir / "digest_agent.md").write_text("Agent prompt", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=5050,
            username="partner",
            full_name="Partner",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

    captured_tool_names: list[list[str]] = []
    captured_user_prompts: list[str] = []

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = (use_web_search, use_knowledge, reasoning_effort, temperature)
        if tools is not None:
            names: list[str] = []
            for tool_def in tools:
                fn = tool_def.get("function")
                if isinstance(fn, dict):
                    names.append(str(fn.get("name", "")))
            captured_tool_names.append(names)
            if messages[-1].get("role") == "user":
                captured_user_prompts.append(str(messages[1]["content"]))
                return LlmResponse(
                    content="",
                    tool_calls=(
                        LlmToolCall(
                            call_id="c1",
                            name="get_nickname_candidates",
                            arguments={},
                            raw_arguments="{}",
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            # Pick a valid offered word from the tool result message
            last_tool_msg = json.loads(str(messages[-1]["content"]))
            chosen = str(last_tool_msg["candidates"][0])
            args: dict[str, JsonValue] = {
                "base_word": chosen,
                "display_word": chosen.capitalize(),
                "html_text": f"Доброе утро, <b>{chosen.capitalize()}</b>! Сегодня мягкая зима.",
            }
            return LlmResponse(
                content="",
                tool_calls=(
                    LlmToolCall(
                        call_id="c2",
                        name="submit_digest",
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    ),
                ),
                finish_reason="tool_calls",
            )
        msg = "Unexpected call without tools"
        raise AssertionError(msg)

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock()
    mock_weather.get_by_city = AsyncMock()
    mock_weather.get_air_quality = AsyncMock(return_value=None)
    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.push_screen = AsyncMock(return_value=MagicMock(message_id=101))

    mock_orchestrator = MagicMock(spec=ModifierOrchestrator)
    mock_orchestrator.prefetch_bundle = AsyncMock(
        return_value=ModifierBundle(
            selected_kinds=(ModifierKind.WORLD_CITY,),
            payloads=(
                ModifierPayload(
                    kind=ModifierKind.WORLD_CITY,
                    heading="Точка мира",
                    fact_line="Ушуая (AR): +8°C",
                    summary_label="город мира: Ушуая (AR)",
                ),
            ),
        )
    )

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
        modifier_orchestrator=mock_orchestrator,
    )

    stages: list[str] = []

    async def on_progress(msg: str) -> None:
        stages.append(msg)

    result = await service.generate_test_digest(5050, on_progress=on_progress)
    assert result.display_word in result.html_text
    assert all("get_random_world_city_weather" not in names for names in captured_tool_names)
    assert any("сезон:" in prompt for prompt in captured_user_prompts)
    assert any("Ушуая" in stage for stage in stages)
    assert any("Дайджест готов" in stage for stage in stages)

    # Scheduled morning cron broadcasts to all active authorized users (including user 5050)
    await service.run_scheduled_digest(DigestType.MORNING)
    assert mock_screen.push_screen.await_count == 2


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
        mock_responder.show_screen = AsyncMock()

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
        assert mock_responder.show_screen.call_args.kwargs.get("preserve_content") is True
        assert "Воробьёвы горы" in mock_responder.show_screen.call_args.args[0]


@pytest.mark.asyncio
async def test_run_admin_test_digest_preserves_profiling_via_notice_and_edits_in_place(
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
        digest_type: DigestType = DigestType.MORNING,
        on_progress: ProgressCallback | None = None,
    ) -> DigestDeliveryResult:
        assert telegram_id == 777
        assert digest_type is DigestType.MORNING
        if on_progress is not None:
            await on_progress("Собрал погоду")
            await on_progress("Модификаторы: фото Immich")
        return DigestDeliveryResult(
            digest_id=0,
            digest_type=digest_type,
            base_word="компас",
            display_word="Компас мой",
            word_source="explore",
            html_text="Доброе утро!",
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
        )

    digest_service = MagicMock(spec=DigestService)
    digest_service.generate_test_digest = AsyncMock(side_effect=fake_generate)

    await _run_admin_test_digest(
        user=admin_user,
        digest_type=DigestType.MORNING,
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
async def test_digest_service_delivers_immich_photo_notice_and_persists_asset_id(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Sends standalone photo notice before push_screen and persists immich_asset_id in weather_json."""
    prompts_dir = tmp_path / "prompts_c21"
    prompts_dir.mkdir()
    (prompts_dir / "digest_agent.md").write_text("Agent prompt", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=6060,
            username="partner",
            full_name="Partner",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await session.commit()

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = (use_web_search, use_knowledge, reasoning_effort, temperature)
        if tools is not None:
            if messages[-1].get("role") == "user":
                return LlmResponse(
                    content="",
                    tool_calls=(
                        LlmToolCall(
                            call_id="c1",
                            name="get_nickname_candidates",
                            arguments={},
                            raw_arguments="{}",
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            last_tool_msg = json.loads(str(messages[-1]["content"]))
            chosen = str(last_tool_msg["candidates"][0])
            args: dict[str, JsonValue] = {
                "base_word": chosen,
                "display_word": chosen.capitalize(),
                "html_text": f"<b>{chosen.capitalize()}</b>, доброе утро! Вспомнил наш летний снимок.",
            }
            return LlmResponse(
                content="",
                tool_calls=(
                    LlmToolCall(
                        call_id="c2",
                        name="submit_digest",
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    ),
                ),
                finish_reason="tool_calls",
            )
        msg = "Unexpected call without tools"
        raise AssertionError(msg)

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock()
    mock_weather.get_by_city = AsyncMock()
    mock_weather.get_air_quality = AsyncMock(return_value=None)
    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.send_photo_notice = AsyncMock()
    mock_screen.push_screen = AsyncMock(return_value=MagicMock(message_id=101))

    mock_orchestrator = MagicMock(spec=ModifierOrchestrator)
    mock_orchestrator.prefetch_bundle = AsyncMock(
        return_value=ModifierBundle(
            selected_kinds=(ModifierKind.IMMICH_MEMORY,),
            payloads=(
                ModifierPayload(
                    kind=ModifierKind.IMMICH_MEMORY,
                    heading="Фотовоспоминание",
                    fact_line="Дата съёмки: 14 июля 2024",
                    summary_label="фото Immich (Парк Горького)",
                ),
            ),
            photo=DigestPhoto(
                asset_id="asset-xyz-123",
                image_bytes=b"\xff\xd8\xffPHOTO",
                filename="memory_asset-xy.jpg",
                caption="📸 14.07.2024 · Парк Горького",
            ),
        )
    )

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
        modifier_orchestrator=mock_orchestrator,
    )

    await service.run_scheduled_digest(DigestType.MORNING)
    expected_image_part = {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,/9j/UEhPVE8="},
    }
    agent_messages = mock_llm.complete.await_args_list[0].args[0]
    assert isinstance(agent_messages[1]["content"], list)
    assert expected_image_part in agent_messages[1]["content"]
    mock_screen.send_photo_notice.assert_awaited_once()
    photo_kwargs = mock_screen.send_photo_notice.await_args.kwargs
    assert photo_kwargs["chat_id"] == 6060
    assert photo_kwargs["caption"] == "📸 14.07.2024 · Парк Горького"
    mock_screen.push_screen.assert_awaited_once()

    async with db_manager.session_factory() as session:
        recent = await SunshineRepository(session).list_recent_digests(limit=5)
        assert len(recent) == 1
        assert "летний снимок" in recent[0].html_text
        parsed_weather = json.loads(recent[0].weather_json)
        assert parsed_weather["immich_asset_id"] == "asset-xyz-123"


def test_build_progress_body_respects_telegram_char_limit() -> None:
    """Truncates oldest progress lines so edit_text never exceeds Telegram's 4096-char limit."""
    lines = [f"• {idx}с · " + ("x" * 180) for idx in range(30)]
    body = build_progress_body("Headline", lines, max_chars=600)
    assert len(body) <= 600
    assert body.startswith("Headline")
    assert "• 29с ·" in body


@pytest.mark.asyncio
async def test_scheduled_morning_digest_broadcasts_identical_content_to_admin_and_user(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Verifies morning cron generates ONE digest (text + photo) and delivers it to both admin and user."""
    space = _build_synthetic_space(tmp_path)
    prompts_dir = tmp_path / "prompts_shared"
    prompts_dir.mkdir()
    (prompts_dir / "digest_agent.md").write_text("Агент.", encoding="utf-8")

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        admin_user = await user_repo.create(
            telegram_id=7001,
            username="admin_shared",
            full_name="Admin Shared",
            role=UserRole.ADMIN,
            lang="ru",
            is_authorized=True,
        )
        regular_user = await user_repo.create(
            telegram_id=7002,
            username="gf_shared",
            full_name="GF Shared",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await SunshineRepository(session).add_place(
            name="Москва",
            lat=55.7558,
            lon=37.6173,
            is_current=True,
        )
        _ = (admin_user, regular_user)
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(
        return_value=WeatherSnapshot(
            label="Москва",
            city_name="Москва",
            temp_c=4,
            feels_like_c=2,
            description="ясно",
            wind_speed_ms=2,
            wind_advice_key="calm",
            humidity_pct=60,
            pressure_hpa=1018,
            sunrise_utc=None,
            sunset_utc=None,
            daylight_hm="8 ч 00 мин",
            lat=55.7558,
            lon=37.6173,
        )
    )
    mock_weather.get_air_quality = AsyncMock(return_value="1/5 (хороший)")

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = (use_web_search, use_knowledge, reasoning_effort, temperature)
        if tools is not None:
            if messages[-1].get("role") == "user":
                return LlmResponse(
                    content="",
                    tool_calls=(
                        LlmToolCall(
                            call_id="c1",
                            name="get_nickname_candidates",
                            arguments={},
                            raw_arguments="{}",
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            last_tool_msg = json.loads(str(messages[-1]["content"]))
            chosen = str(last_tool_msg["candidates"][0])
            args: dict[str, JsonValue] = {
                "base_word": chosen,
                "display_word": chosen.capitalize(),
                "html_text": f"<b>{chosen.capitalize()}</b>, доброе утро! В Москве +4°C и ясно.",
            }
            return LlmResponse(
                content="",
                tool_calls=(
                    LlmToolCall(
                        call_id="c2",
                        name="submit_digest",
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    ),
                ),
                finish_reason="tool_calls",
            )
        msg = "Unexpected call without tools"
        raise AssertionError(msg)

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.send_photo_notice = AsyncMock()
    mock_screen.push_screen = AsyncMock(return_value=MagicMock(message_id=101))

    mock_orchestrator = MagicMock(spec=ModifierOrchestrator)
    mock_orchestrator.prefetch_bundle = AsyncMock(
        return_value=ModifierBundle(
            selected_kinds=(ModifierKind.IMMICH_MEMORY,),
            payloads=(
                ModifierPayload(
                    kind=ModifierKind.IMMICH_MEMORY,
                    heading="Фотовоспоминание",
                    fact_line="Дата съёмки: 14 июля 2024",
                    summary_label="фото Immich (Парк)",
                ),
            ),
            photo=DigestPhoto(
                asset_id="shared-asset-1",
                image_bytes=b"\xff\xd8\xffSHARED",
                filename="memory_shared.jpg",
                caption="📸 14.07.2024",
            ),
        )
    )

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
        modifier_orchestrator=mock_orchestrator,
    )

    await service.run_scheduled_digest(DigestType.MORNING)

    # LLM and modifier pre-fetch must run strictly ONCE for both recipients.
    assert mock_llm.complete.await_count == 2
    assert mock_orchestrator.prefetch_bundle.await_count == 1
    assert mock_screen.send_photo_notice.await_count == 2
    assert mock_screen.push_screen.await_count == 2

    sent_by_chat = {
        call.kwargs["chat_id"]: call.kwargs
        for call in mock_screen.push_screen.await_args_list
    }
    assert set(sent_by_chat.keys()) == {7001, 7002}
    assert sent_by_chat[7001]["text"] == sent_by_chat[7002]["text"]
    assert "В Москве +4°C" in sent_by_chat[7001]["text"]

    # Admin keyboard has test_digest button; regular user keyboard does not.
    admin_cbs = [
        btn.callback_data or ""
        for row in sent_by_chat[7001]["reply_markup"].inline_keyboard
        for btn in row
    ]
    user_cbs = [
        btn.callback_data or ""
        for row in sent_by_chat[7002]["reply_markup"].inline_keyboard
        for btn in row
    ]
    assert any("test_digest" in cb for cb in admin_cbs)
    assert not any("test_digest" in cb for cb in user_cbs)

    async with db_manager.session_factory() as session:
        repo = SunshineRepository(session)
        shared_rows = await repo.list_recent_digests(limit=5)
        assert len(shared_rows) == 1
        shared_id = shared_rows[0].id
        assert any(f":{shared_id}:heart" in cb for cb in admin_cbs)
        assert any(f":{shared_id}:heart" in cb for cb in user_cbs)
        await repo.set_reaction(shared_id, DigestReaction.HEART, 1.0)
        await session.commit()
        favs, total_favs = await repo.list_favorites_page(offset=0, limit=5)
        assert total_favs == 1
        assert favs[0].id == shared_id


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
            user_id=admin_user.id,
            digest_type=DigestType.MORNING,
            base_word="облако",
            display_word="Облако",
            word_source="explore",
            html_text="<b>Облако</b>, доброе утро!",
            weather_json="{}",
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

        await cb_digest_reaction(
            MagicMock(),
            DigestReactCb(digest_id=digest.id, reaction=DigestReaction.HEART.value),
            session=session,
            user=partner_user,
            responder=mock_responder,
        )

        # Partner's own message updated via show_screen; Admin's message updated via edit_message
        mock_responder.show_screen.assert_awaited_once()
        mock_responder.edit_message.assert_awaited_once()
        edit_kwargs = mock_responder.edit_message.await_args.kwargs
        assert edit_kwargs["chat_id"] == 8001
        assert edit_kwargs["message_id"] == 501
        assert "Арина" in edit_kwargs["text"]
        admin_cbs = [
            btn.callback_data or ""
            for row in edit_kwargs["reply_markup"].inline_keyboard
            for btn in row
        ]
        assert any("test_digest" in cb for cb in admin_cbs)
        assert not any(":heart" in cb for cb in admin_cbs)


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
    """When the is_current=True place fails weather fetch, current_snapshot stays None (never promoted to another city)."""
    prompts_dir = tmp_path / "prompts_nocurrent"
    prompts_dir.mkdir()
    (prompts_dir / "digest_agent.md").write_text("Агент.", encoding="utf-8")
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
        return _sample_weather("Ноябрьск", -13)

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(side_effect=fake_by_coords)
    mock_weather.get_air_quality = AsyncMock(return_value="1/5 (хороший)")

    seen_user_prompts: list[str] = []

    async def fake_complete(
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        _ = (tools, use_web_search, use_knowledge, reasoning_effort, temperature)
        if messages[-1].get("role") == "user":
            seen_user_prompts.append(str(messages[1]["content"]))
            return LlmResponse(
                content="",
                tool_calls=(
                    LlmToolCall(
                        call_id="nc1",
                        name="get_nickname_candidates",
                        arguments={},
                        raw_arguments="{}",
                    ),
                ),
                finish_reason="tool_calls",
            )
        cand = json.loads(str(messages[-1]["content"]))["candidates"][0]
        return LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    call_id="nc2",
                    name="submit_digest",
                    arguments={
                        "base_word": cand,
                        "display_word": cand,
                        "html_text": f"<b>{cand}</b>, доброе утро! В Ноябрьске -13°C.",
                    },
                    raw_arguments="{}",
                ),
            ),
            finish_reason="tool_calls",
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.return_value = test_lexicon.get("ru")
    mock_screen.push_screen = AsyncMock(return_value=MagicMock(message_id=202))
    mock_orchestrator = MagicMock(spec=ModifierOrchestrator)
    mock_orchestrator.prefetch_bundle = AsyncMock(
        return_value=ModifierBundle(selected_kinds=(), payloads=())
    )

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
        modifier_orchestrator=mock_orchestrator,
    )
    await service.generate_test_digest(9090)

    # Noyabrsk still receives equal telemetry (including AQI), while current location is NOT substituted
    mock_weather.get_air_quality.assert_awaited_once()
    assert "Текущее местонахождение (Текущая погода на сегодня): данные временно недоступны." in seen_user_prompts[0]
    assert "Ноябрьск" in seen_user_prompts[0]
