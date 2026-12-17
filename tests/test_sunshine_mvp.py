"""Offline tests for sunshine-bot MVP services (DigestService, NoteService, SupportService).

Responsibility:
    Verifies the complete agentic morning digest loop (step-1 web_search gating,
    blind shortlist stripping, invalid base_word self-correction, RAG citation removal,
    DB persistence, and LLM outage fallback), `/note` date parsing, and support generation.

Invariants:
    - 100% offline: uses in-memory SQLite, synthetic NicknameSpace, and mock clients.

Dependencies:
    json, datetime, unittest.mock, numpy, pytest, sqlalchemy, bot_core.*.

Extension Point:
    Add Phase 2 handler/service tests (e.g. cartographic maps, Immich memories) here.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from aiogram.types import CallbackQuery

from bot_core.application.digest_service import (
    DigestService,
    build_sampler_state,
    strip_rag_citations,
)
from bot_core.application.note_service import NoteService
from bot_core.config.settings import Settings
from bot_core.domain.enums import UserRole
from bot_core.domain.sunshine import DigestReaction, DigestType
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    LlmResponse,
    LlmToolCall,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.clients.openweather import OpenWeatherClient, WeatherSnapshot
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    load_nickname_space,
)
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.messaging.screen_manager import ScreenManager
from bot_core.presentation.middlewares.callback_ack import InstantCallbackAckMiddleware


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
        description="snow",
        humidity_pct=82,
        pressure_hpa=1012,
        sunrise_utc=None,
        sunset_utc=None,
        daylight_hm="7h 12m",
    )


def test_strip_rag_citations_removes_brackets_cleanly() -> None:
    """Strips inline `[15]` RAG markers while keeping Telegram HTML intact."""
    raw = "<b>Morning!</b> Peru lost 59% of glacier area [15] since 1962 [2]."
    assert strip_rag_citations(raw) == "<b>Morning!</b> Peru lost 59% of glacier area since 1962."


@pytest.mark.asyncio
async def test_digest_service_agentic_loop_and_web_search_gating(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Runs full 2-step tool loop, enforces step-1 web_search, and persists DB state."""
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
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("MSU", -5))
    mock_weather.get_by_city = AsyncMock(return_value=_sample_weather("Kirov", -12))

    recorded_flags: list[tuple[bool, bool]] = []
    seen_candidates: list[str] = []

    async def fake_complete(
        messages: list[ChatMessage],
        *,
        tools: list[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
    ) -> LlmResponse:
        _ = tools
        recorded_flags.append((use_web_search, use_knowledge))
        if len(recorded_flags) == 1:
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
        tool_msg = messages[-1]
        payload = json.loads(str(tool_msg["content"]))
        if len(recorded_flags) == 2:
            assert "source" not in payload
            seen_candidates.extend(payload["candidates"])
            # First try an invented word to verify self-correction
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
                            "html_text": "<b>Oops</b>",
                        },
                        raw_arguments="{}",
                    ),
                ),
            )
        assert "error" in payload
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
                        "html_text": f"<b>Morning, {chosen}!</b> Fresh glacier news [15].",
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
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
    )
    result = await service.generate_and_send_digest(777, digest_type=DigestType.MORNING)

    assert not result.used_fallback
    assert result.base_word == seen_candidates[0]
    assert result.display_word == f"{seen_candidates[0]}!"
    assert "[15]" not in result.html_text
    assert recorded_flags[0] == (test_settings.llm.enable_web_search, False)
    assert recorded_flags[1] == (False, False)
    assert recorded_flags[2] == (False, False)
    mock_screen.push_screen.assert_awaited_once()

    async with db_manager.session_factory() as session:
        repo = SunshineRepository(session)
        stored = await repo.get_digest_by_id(result.digest_id)
        assert stored is not None
        assert stored.base_word == result.base_word
        cooldown = await repo.get_recent_shortlist_words(
            ref_date=datetime.now(tz=test_settings.tz).date(),
            cooldown_days=3,
        )
        assert result.base_word in cooldown


@pytest.mark.asyncio
async def test_digest_service_falls_back_on_llm_error(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Delivers localized weather fallback digest when OpenWebUI is unreachable."""
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=888,
            username="fallback_user",
            full_name="Fallback User",
            role=UserRole.USER,
            lang="en",
            is_authorized=True,
        )
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(return_value=_sample_weather("MSU", -3))
    mock_weather.get_by_city = AsyncMock(return_value=_sample_weather("Kirov", -9))

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=LlmClientError("gateway down"))

    mock_screen = MagicMock(spec=ScreenManager)
    mock_screen.lexicon_for.side_effect = test_lexicon.get
    mock_screen.push_screen = AsyncMock(return_value=None)

    service = DigestService(
        session_factory=db_manager.session_factory,
        weather_client=mock_weather,
        llm_client=mock_llm,
        screen_manager=mock_screen,
        settings=test_settings,
        nickname_space=space,
    )
    result = await service.generate_and_send_digest(888)

    assert result.used_fallback is True
    assert result.word_source == "fallback"
    assert "MSU" in result.html_text
    mock_screen.push_screen.assert_awaited_once()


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
                        "summary": "Thesis pre-defense",
                        "event_date": "2026-12-17",
                        "event_time": "14:30",
                    },
                    raw_arguments="{}",
                ),
            ),
        )
    )
    service = NoteService(llm_client=mock_llm, settings=test_settings)

    async with db_manager.session_factory() as session:
        note = await service.create_note_from_text(
            session=session,
            author_telegram_id=100,
            raw_text="tomorrow 14:30 thesis pre-defense",
        )
        assert note.summary == "Thesis pre-defense"
        assert note.event_date == date(2026, 12, 17)
        assert note.event_time == time(14, 30)
        assert note.expires_at is not None

        mock_llm.complete = AsyncMock(side_effect=LlmClientError("offline"))
        fallback_note = await service.create_note_from_text(
            session=session,
            author_telegram_id=100,
            raw_text="buy tea",
        )
        assert fallback_note.summary == "buy tea"
        assert fallback_note.event_date is None


@pytest.mark.asyncio
async def test_instant_callback_ack_middleware_answers_before_handler() -> None:
    """InstantCallbackAckMiddleware calls event.answer() BEFORE running the handler."""
    order: list[str] = []

    async def fake_answer() -> None:
        order.append("ack")

    async def fake_handler(event: object, data: dict[str, object]) -> str:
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

        digests = await repo.list_recent_digests(user.id, limit=10)

    state = build_sampler_state(
        digests=digests,
        recent_shortlist_words={"word003"},
        space=space,
        now_utc=datetime.now(tz=UTC),
    )
    assert len(state.likes) == 1
    assert len(state.dislikes) == 1
    assert space.word_to_index["word003"] in state.session_excluded
