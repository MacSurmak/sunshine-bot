"""Tests for zero-slash-commands invariant, PinnedNicknameStore, and ChatAgentService."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from aiogram import Bot
from fakeredis.aioredis import FakeRedis

from bot_core.application.chat_agent import ChatAgentReply, ChatAgentService, ChatHistoryStore
from bot_core.application.chat_coordinator import ChatCoordinator
from bot_core.application.daily_planner import DailyPlan, DailyPlanStore, build_daily_plan
from bot_core.application.note_service import compute_note_expires_at, validate_note_not_in_past
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.pipeline.artifacts import COMPOSER_BRIEFS, NICKNAME_SELECTIONS
from bot_core.application.pipeline.bus import ArtifactBus
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.modifiers import NicknameModifier
from bot_core.application.pipeline.subagent import SubagentRunner
from bot_core.application.word_overrides import WordEmbedWorker, add_word_overrides
from bot_core.config.settings import Settings
from bot_core.domain.enums import UserRole
from bot_core.domain.formatting import JsonValue, markdown_to_telegram_html
from bot_core.domain.sunshine import ContextNote, WordOverride, WordOverrideStatus
from bot_core.infrastructure.clients.embedder import EmbedderClient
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
    NicknameSpaceStore,
    load_nickname_space,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.lexicon.loader import load_lexicon
from bot_core.presentation.handlers.sunshine import msg_chat_agent
from bot_core.presentation.keyboards.paginator import paginate_sequence
from bot_core.presentation.keyboards.sunshine_kb import notes_kb, word_overrides_kb

_TEST_TEMPLATE: Final[str] = "Instruct: Represent noun\nQuery: {word}"


def _write_minimal_space(path: Path, words: list[str], vectors: list[list[float]]) -> None:
    n = len(words)
    dim = len(vectors[0])
    np.savez(
        path,
        words=np.array(words, dtype=str),
        lemmas=np.array(words, dtype=str),
        E=np.array(vectors, dtype=np.float16),
        zipf=np.full(n, 4.5, dtype=np.float16),
        r_k=np.full(n, 0.5, dtype=np.float32),
        b_init=np.zeros(n, dtype=np.float32),
        gender=np.zeros(n, dtype=np.int8),
        number=np.zeros(n, dtype=np.int8),
        is_indeclinable=np.zeros(n, dtype=np.bool_),
        mu=np.zeros(dim, dtype=np.float32),
        w_pca=np.eye(dim, dtype=np.float32),
        meta_json=np.array(
            json.dumps({"instruction_template": _TEST_TEMPLATE, "csls_k": 1}),
            dtype=str,
        ),
    )

def test_no_non_start_slash_commands_in_handlers() -> None:
    """Enforces the invariant that only `/start` (`CommandStart`) exists across all handlers."""
    handlers_dir = Path("src/bot_core/presentation/handlers")
    offenders: list[str] = []
    for py_file in sorted(p for p in handlers_dir.iterdir() if p.is_file() and p.suffix == ".py"):
        content = py_file.read_text(encoding="utf-8")
        if "Command(" in content:
            offenders.append(py_file.name)
    assert offenders == [], f"Found forbidden slash Command(...) handlers in: {offenders}"


@pytest.mark.asyncio
async def test_pinned_nickname_store_next_and_date_lifecycle() -> None:
    """`next` is one-shot and takes precedence over date-scoped pins; `date` persists all day."""
    fake_redis = FakeRedis(decode_responses=False)
    store = PinnedNicknameStore(fake_redis)
    today = date(2026, 12, 23)
    tomorrow = date(2026, 12, 24)

    await store.pin_for_date(tomorrow, "пусяндрий")
    await store.pin_next("солнышко")

    summary = await store.get_summary(today)
    assert summary["next"] == "солнышко"
    assert summary["2026-12-24"] == "пусяндрий"

    # First resolve consumes `next`
    assert await store.resolve_for_digest(tomorrow) == "солнышко"
    # Subsequent resolves on tomorrow reuse the date-scoped pin
    assert await store.resolve_for_digest(tomorrow) == "пусяндрий"
    assert await store.resolve_for_digest(tomorrow) == "пусяндрий"

    removed = await store.clear(scope="tomorrow", today=today)
    assert removed == 1
    assert await store.resolve_for_digest(tomorrow) is None
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_nickname_and_pet_modifiers_honor_pinned_store_without_llm(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """Active pinned nickname bypasses LLM subagent and favorite draw in NicknameModifier."""
    fake_redis = FakeRedis(decode_responses=False)
    store = PinnedNicknameStore(fake_redis)
    today = date(2026, 12, 23)
    await store.pin_for_date(today, "пусяндрий")

    space_path = tmp_path / "space.npz"
    _write_minimal_space(space_path, ["солнышко", "ягодка"], [[1.0, 0.0], [0.0, 1.0]])
    space_store = NicknameSpaceStore(path=space_path, space=load_nickname_space(space_path))
    subagent = MagicMock(spec=SubagentRunner)
    subagent.run = AsyncMock(side_effect=AssertionError("LLM must not be called when pinned"))

    def _ctx() -> PipelineContext:
        return PipelineContext(
            bus=ArtifactBus(),
            session_factory=db_manager.session_factory,
            subagent=subagent,
            slot_id="digest_1",
            slot_label="Выпуск #1",
            reference_local_dt=datetime(2026, 12, 23, 9, 30, tzinfo=test_settings.tz),
            history=MagicMock(),
        )

    ctx1 = _ctx()
    nick_mod = NicknameModifier(
        space=space_store,
        taste_count=5,
        explore_count=5,
        history_context_days=10,
        pinned_store=store,
    )
    await nick_mod.run(ctx1)
    sels1 = ctx1.bus.get(NICKNAME_SELECTIONS)
    assert len(sels1) == 1
    assert sels1[0].base_word == "пусяндрий"
    assert sels1[0].word_source == "pinned"
    briefs1 = ctx1.bus.get(COMPOSER_BRIEFS)
    assert len(briefs1) == 1
    assert "пусяндрий" in briefs1[0].body
    subagent.run.assert_not_awaited()
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_chat_agent_admin_adds_word_rating_embeds_and_pins_tomorrow(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """Admin natural-language message triggers add_rated_words (with embedding) + pin_nickname(tomorrow)."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "chat_agent.md").write_text("Chat agent system prompt", encoding="utf-8")

    space_path = tmp_path / "space.npz"
    _write_minimal_space(space_path, ["солнышко"], [[1.0, 0.0]])
    space_store = NicknameSpaceStore(path=space_path, space=load_nickname_space(space_path))
    fake_redis = FakeRedis(decode_responses=False)
    pinned_store = PinnedNicknameStore(fake_redis)

    embedder = MagicMock(spec=EmbedderClient)
    embedder.embed_texts = AsyncMock(return_value=np.array([[0.0, 1.0]], dtype=np.float32))

    call_log: list[int] = []

    async def fake_complete(
        *,
        messages: list[ChatMessage],
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        call_log.append(1)
        _ = messages, tools
        if len(call_log) == 1:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="c1",
                        name="add_words",
                        arguments={"words": ["пусяндрий"]},
                        raw_arguments=json.dumps({"words": ["пусяндрий"]}, ensure_ascii=False),
                    ),
                    LlmToolCall(
                        call_id="c2",
                        name="pin_nickname",
                        arguments={"word": "пусяндрий", "scope": "tomorrow"},
                        raw_arguments=json.dumps(
                            {"word": "пусяндрий", "scope": "tomorrow"},
                            ensure_ascii=False,
                        ),
                    ),
                ),
            )
        return LlmResponse(
            content="Готово! Добавил «пусяндрий» в список прозвищ и закрепил его на завтра.",
            finish_reason="stop",
            tool_calls=(),
        )

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_weather = MagicMock(spec=OpenWeatherClient)

    agent = ChatAgentService(
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        openweather_client=mock_weather,
        settings=test_settings,
        nickname_space_store=space_store,
        embedder_client=embedder,
        pinned_store=pinned_store,
    )

    async with db_manager.session_factory() as session:
        admin = await UserRepository(session).create(
            telegram_id=9001,
            username="admin_chat",
            full_name="Admin",
            lang="ru",
            role=UserRole.ADMIN,
            is_authorized=True,
        )
        await session.commit()

        reply = await agent.handle_message(
            text="Добавь прозвище пусяндрий и поставь его на завтра",
            user=admin,
            session=session,
            lang="ru",
        )
        assert "пусяндрий" in reply.text
        rated_items = await SunshineRepository(session).list_word_overrides()
        assert [(p.word, p.status) for p in rated_items] == [("пусяндрий", "favorite")]

    assert "пусяндрий" in space_store.space.word_to_index
    embedder.embed_texts.assert_awaited_once_with([_TEST_TEMPLATE.format(word="пусяндрий")], expected_dim=2)
    tomorrow = datetime.now(test_settings.tz).date()
    summary = await pinned_store.get_summary(tomorrow)
    assert "пусяндрий" in summary.values()
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_chat_agent_non_admin_isolated_and_weather_works(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """Non-admin receives only user tools and gets native WeatherSnapshot on weather query."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "chat_agent.md").write_text("Chat agent system prompt", encoding="utf-8")

    seen_tool_names: list[str] = []
    call_log: list[int] = []

    async def fake_complete(
        *,
        messages: list[ChatMessage],
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        call_log.append(1)
        _ = messages
        if tools:
            for item in tools:
                fn = item.get("function")
                if isinstance(fn, dict):
                    raw_name = fn.get("name")
                    if isinstance(raw_name, str):
                        seen_tool_names.append(raw_name)
        if len(call_log) == 1:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="c1",
                        name="get_weather",
                        arguments={"city": "Ноябрьск"},
                        raw_arguments=json.dumps({"city": "Ноябрьск"}, ensure_ascii=False),
                    ),
                ),
            )
        return LlmResponse(content="Погода в Ноябрьске загружена.", finish_reason="stop", tool_calls=())

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.geocode_city = AsyncMock(return_value=[])
    now_utc = datetime.now(UTC)
    snap = WeatherSnapshot(
        label="Ноябрьск",
        city_name="Ноябрьск",
        temp_c=-18,
        feels_like_c=-24,
        humidity_pct=80,
        wind_speed_ms=4,
        wind_advice_key="calm",
        pressure_hpa=1020,
        description="ясно",
        sunrise_utc=now_utc,
        sunset_utc=now_utc,
        daylight_hm="05:00",
        lat=63.2,
        lon=75.45,
    )
    mock_weather.get_by_city = AsyncMock(return_value=snap)

    agent = ChatAgentService(
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        openweather_client=mock_weather,
        settings=test_settings,
    )

    async with db_manager.session_factory() as session:
        regular_user = await UserRepository(session).create(
            telegram_id=9002,
            username="arina_chat",
            full_name="Arina",
            lang="ru",
            role=UserRole.USER,
            is_authorized=True,
        )
        await session.commit()

        reply = await agent.handle_message(
            text="Какая погода в Ноябрьске?",
            user=regular_user,
            session=session,
            lang="ru",
        )

    assert "add_words" not in seen_tool_names
    assert "pin_nickname" not in seen_tool_names
    assert "get_weather" in seen_tool_names
    assert reply.weather_snapshot is snap


@pytest.mark.asyncio
async def test_msg_chat_agent_sends_native_typing_status(test_settings: Settings) -> None:
    """`msg_chat_agent` emits native Telegram `typing` chat action without junk status messages."""
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_chat_action = AsyncMock(return_value=True)

    mock_msg = MagicMock()
    mock_msg.text = "Привет, добавь прозвище пусяндрий"
    mock_msg.bot = mock_bot
    mock_msg.chat.id = 4242

    mock_agent = MagicMock(spec=ChatAgentService)
    async def _slow_reply(**_kwargs: str) -> ChatAgentReply:
        await asyncio.sleep(0.02)
        return ChatAgentReply(text="Готово!")

    mock_agent.handle_message = AsyncMock(side_effect=_slow_reply)

    mock_responder = MagicMock()
    mock_responder.lang = "ru"
    mock_responder.send_card = AsyncMock()

    mock_user = MagicMock()
    mock_session = MagicMock()

    await msg_chat_agent(
        mock_msg,
        session=mock_session,
        settings=test_settings,
        user=mock_user,
        chat_agent=mock_agent,
        responder=mock_responder,
    )

    mock_bot.send_chat_action.assert_awaited()
    assert mock_bot.send_chat_action.await_args.kwargs["action"] == "typing"
    assert mock_bot.send_chat_action.await_args.kwargs["chat_id"] == 4242
    mock_responder.send_card.assert_awaited_once_with("Готово!")


@pytest.mark.asyncio
async def test_dry_run_nickname_modifier_preserves_next_pin(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """Dry-run tests peek `_NEXT_KEY` without deleting it; real runs consume it once."""
    fake_redis = FakeRedis(decode_responses=False)
    store = PinnedNicknameStore(fake_redis)
    await store.pin_next("пусяндрий")

    space_path = tmp_path / "space.npz"
    _write_minimal_space(space_path, ["солнышко"], [[1.0, 0.0]])
    space_store = NicknameSpaceStore(path=space_path, space=load_nickname_space(space_path))
    subagent = MagicMock(spec=SubagentRunner)
    subagent.run = AsyncMock(side_effect=AssertionError("LLM must not run when pinned"))

    nick_mod = NicknameModifier(
        space=space_store,
        taste_count=5,
        explore_count=5,
        history_context_days=10,
        pinned_store=store,
    )
    ref_dt = datetime(2026, 12, 24, 18, 15, tzinfo=test_settings.tz)

    dry_ctx = PipelineContext(
        bus=ArtifactBus(),
        session_factory=db_manager.session_factory,
        subagent=subagent,
        slot_id="test",
        slot_label="Тест",
        reference_local_dt=ref_dt,
        history=MagicMock(),
        is_dry_run=True,
    )
    await nick_mod.run(dry_ctx)
    assert "пусяндрий" in dry_ctx.bus.get(COMPOSER_BRIEFS)[0].body
    assert (await store.get_summary(ref_dt.date())).get("next") == "пусяндрий"

    prod_ctx = PipelineContext(
        bus=ArtifactBus(),
        session_factory=db_manager.session_factory,
        subagent=subagent,
        slot_id="digest_1",
        slot_label="Выпуск #1",
        reference_local_dt=ref_dt,
        history=MagicMock(),
        is_dry_run=False,
    )
    await nick_mod.run(prod_ctx)
    assert "пусяндрий" in prod_ctx.bus.get(COMPOSER_BRIEFS)[0].body
    assert "next" not in await store.get_summary(ref_dt.date())
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_word_embed_worker_saves_immediately_and_embeds_async(
    tmp_path: Path,
    db_manager: DatabaseManager,
) -> None:
    """`add_rated_words` returns immediately while `WordEmbedWorker` updates `.npz` in background."""
    space_path = tmp_path / "space.npz"
    _write_minimal_space(space_path, ["солнышко"], [[1.0, 0.0]])
    space_store = NicknameSpaceStore(path=space_path, space=load_nickname_space(space_path))

    embedder = MagicMock(spec=EmbedderClient)
    embedder.embed_texts = AsyncMock(return_value=np.array([[0.0, 1.0]], dtype=np.float32))
    notices: list[tuple[int, str]] = []

    async def _on_notify(chat_id: int, text: str) -> None:
        notices.append((chat_id, text))

    worker = WordEmbedWorker(
        space_store=space_store,
        embedder=embedder,
        notify_cb=_on_notify,
    )
    worker.start()
    try:
        async with db_manager.session_factory() as session:
            result = await add_word_overrides(
                words=["пусяндрий", "солнышко"],
                status=WordOverrideStatus.FAVORITE,
                session=session,
                space_store=space_store,
                embed_worker=worker,
                notify_chat_id=9001,
            )
            assert result.embed_status == "queued"
            assert result.queued_for_embed == ("пусяндрий",)
            assert result.already_in_space == ("солнышко",)

        await worker.drain_for_tests()
        assert "пусяндрий" in space_store.space.word_to_index
        assert worker.pending_lemmas() == frozenset()
        assert len(notices) == 1
        assert notices[0][0] == 9001
        assert "пусяндрий" in notices[0][1]
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_chat_agent_pin_accepts_any_word_without_dictionary_gate(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """`pin_nickname` pins any normalized word directly without an artificial word list restriction."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "chat_agent.md").write_text("Chat agent system prompt", encoding="utf-8")

    fake_redis = FakeRedis(decode_responses=False)
    pinned_store = PinnedNicknameStore(fake_redis)
    tool_outputs: list[dict[str, JsonValue]] = []
    step: list[int] = []

    async def fake_complete(
        *,
        messages: list[ChatMessage],
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = tools
        step.append(1)
        if len(step) == 1:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="c1",
                        name="pin_nickname",
                        arguments={"word": "Пусяндрий", "scope": "next"},
                        raw_arguments=json.dumps({"word": "Пусяндрий", "scope": "next"}, ensure_ascii=False),
                    ),
                ),
            )
        last_tool_msg = messages[-1]["content"]
        assert isinstance(last_tool_msg, str)
        tool_outputs.append(json.loads(last_tool_msg))
        return LlmResponse(content="Закрепил «пусяндрий» на ближайший выпуск.", finish_reason="stop", tool_calls=())

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    agent = ChatAgentService(
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        openweather_client=MagicMock(spec=OpenWeatherClient),
        settings=test_settings,
        pinned_store=pinned_store,
    )

    async with db_manager.session_factory() as session:
        admin = await UserRepository(session).create(
            telegram_id=9003,
            username="admin_pin",
            full_name="Admin",
            lang="ru",
            role=UserRole.ADMIN,
            is_authorized=True,
        )
        await session.commit()

        reply = await agent.handle_message(
            text="Поставь пусяндрий на следующий дайджест",
            user=admin,
            session=session,
            lang="ru",
        )
        assert "пусяндрий" in reply.text
        assert reply.mutated is True

    assert tool_outputs[0]["status"] == "ok"
    assert tool_outputs[0]["word"] == "пусяндрий"
    assert (await pinned_store.get_summary(datetime.now(test_settings.tz).date())).get("next") == "пусяндрий"
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_note_ssot_past_time_guard_update_note_and_redis_history(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """SSOT note helpers reject today's past times, compute finite TTL, and ChatHistoryStore persists turns."""
    ref_now = datetime(2026, 12, 24, 18, 21, tzinfo=test_settings.tz)
    assert validate_note_not_in_past(
        event_date=date(2026, 12, 24),
        event_time=time(9, 0),
        now_local=ref_now,
    ) is not None
    assert validate_note_not_in_past(
        event_date=date(2026, 12, 24),
        event_time=time(21, 0),
        now_local=ref_now,
    ) is None
    undated_exp = compute_note_expires_at(event_date=None, tz=test_settings.tz, now_local=ref_now)
    assert undated_exp > ref_now.astimezone(UTC)

    fake_redis = FakeRedis(decode_responses=False)
    history_store = ChatHistoryStore(fake_redis)
    await history_store.append_turn(
        user_id=9004,
        user_text="Забрать стаканы до 9",
        assistant_text="Записал заметку #1.",
        tool_summaries=["add_note(#1)"],
    )
    loaded = await history_store.load(9004)
    assert len(loaded) == 2
    assert "add_note(#1)" in str(loaded[1]["content"])
    await history_store.clear(9004)
    assert await history_store.load(9004) == []

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "chat_agent.md").write_text("Chat agent system prompt", encoding="utf-8")

    tomorrow = (datetime.now(test_settings.tz) + timedelta(days=1)).date().isoformat()
    step: list[int] = []

    async def fake_complete(
        *,
        messages: list[ChatMessage],
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = messages, tools
        step.append(1)
        if len(step) == 1:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="n1",
                        name="add_note",
                        arguments={"summary": "Забрать стаканы", "event_date": tomorrow, "event_time": "09:00"},
                        raw_arguments="{}",
                    ),
                ),
            )
        if len(step) == 2:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="n2",
                        name="update_note",
                        arguments={"note_id": 1, "summary": "Забрать стаканы", "event_time": "21:00"},
                        raw_arguments="{}",
                    ),
                ),
            )
        return LlmResponse(content="Обновил время на 21:00.", finish_reason="stop", tool_calls=())

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    agent = ChatAgentService(
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        openweather_client=MagicMock(spec=OpenWeatherClient),
        settings=test_settings,
        redis_client=fake_redis,
    )

    async with db_manager.session_factory() as session:
        admin = await UserRepository(session).create(
            telegram_id=9004,
            username="admin_notes",
            full_name="Admin",
            lang="ru",
            role=UserRole.ADMIN,
            is_authorized=True,
        )
        await session.commit()

        await agent.handle_message(text="Забрать стаканы", user=admin, session=session, lang="ru")
        notes = await SunshineRepository(session).list_all_active_notes()
        assert len(notes) == 1
        assert notes[0].event_time == time(21, 0)
        assert notes[0].expires_at is not None

    persisted = await history_store.load(admin.telegram_id)
    assert len(persisted) == 2
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_chat_coordinator_coalesces_burst_and_tracks_epoch() -> None:
    """`ChatCoordinator` merges rapid burst messages into one turn and invalidates stale epochs."""
    coord = ChatCoordinator(debounce_sec=0.05)
    received: list[tuple[str, int]] = []

    async def _on_turn(batch: str, epoch: int) -> None:
        received.append((batch, epoch))

    t1 = asyncio.create_task(coord.submit_message(chat_id=77, text="Первая строка", on_turn=_on_turn))
    await asyncio.sleep(0.01)
    t2 = asyncio.create_task(coord.submit_message(chat_id=77, text="Вторая строка", on_turn=_on_turn))
    await asyncio.gather(t1, t2)

    assert received == [("Первая строка\nВторая строка", 0)]
    new_epoch = coord.bump_epoch(77)
    assert new_epoch == 1
    assert coord.is_epoch_current(77, 0) is False
    assert coord.is_epoch_current(77, 1) is True


def test_ssot_paginator_and_list_keyboards_are_uniform() -> None:
    """`paginate_sequence` clamps bounds and `notes_kb`/`word_overrides_kb` render 1 item per row + pagination."""
    page_slice = paginate_sequence(list(range(1, 13)), page=99, page_size=5)
    assert page_slice.page == 3
    assert page_slice.total_pages == 3
    assert page_slice.items == (11, 12)

    lexicon = load_lexicon(Path("locales"), languages=("ru",), default_language="ru")
    l10n = lexicon.get("ru")
    now_utc = datetime.now(UTC)

    notes = [
        ContextNote(
            id=idx,
            raw_text=f"Заметка {idx}",
            summary=f"Очень длинный текст заметки номер {idx} для проверки обрезки",
            event_date=date(2026, 12, 24),
            event_time=None,
            is_done=False,
            expires_at=now_utc + timedelta(days=3),
            created_at=now_utc,
        )
        for idx in range(1, 4)
    ]
    n_kb = notes_kb(l10n, notes, page=1, total_pages=2)
    # 3 single-button note rows + 1 pagination row + 1 add row + 1 back row = 6 rows
    assert len(n_kb.inline_keyboard) == 6
    assert all(len(row) == 1 for row in n_kb.inline_keyboard[:3])

    ratings = [
        WordOverride(id=1, word="пусяндрий", lemma="пусяндрий", status=WordOverrideStatus.FAVORITE.value, gender="masc", created_at=now_utc),
        WordOverride(id=2, word="муся", lemma="муся", status=WordOverrideStatus.BLOCKED.value, gender="femn", created_at=now_utc),
    ]
    p_kb = word_overrides_kb(
        l10n,
        ratings,
        page=1,
        total_pages=2,
        vocab={"муся": 0},
        pending_lemmas=frozenset({"пусяндрий"}),
    )
    assert "⏳" in p_kb.inline_keyboard[1][0].text
    assert "✓" in p_kb.inline_keyboard[2][0].text


def test_markdown_to_telegram_html_renders_safe_formatting() -> None:
    """SSOT converter renders Markdown bold/italic/code/bullets into valid Telegram HTML and escapes raw tags."""
    raw = "**Мои инструменты:**\n* **Заметки:** `<script>alert(1)</script>` и *курсив*\n### Итог"
    rendered = markdown_to_telegram_html(raw)
    assert "<b>Мои инструменты:</b>" in rendered
    assert "• <b>Заметки:</b> <code>&lt;script&gt;alert(1)&lt;/script&gt;</code> и <i>курсив</i>" in rendered
    assert "<b>Итог</b>" in rendered
    assert "<script>" not in rendered


@pytest.mark.asyncio
async def test_daily_planner_edge_jitter_and_targeted_edits(test_settings: Settings) -> None:
    """First/last digests anchor to window edges within jitter while interior entries stay spaced; edit_plan mutates cleanly."""
    registered = frozenset(test_settings.digest.modifiers.keys())
    plan_date = date(2026, 12, 25)
    for _ in range(20):
        plan = build_daily_plan(
            plan_date=plan_date,
            tz=test_settings.tz,
            settings=test_settings.digest,
            registered_ids=registered,
        )
        assert len(plan.entries) >= 3
        first_min = plan.entries[0].run_at.hour * 60 + plan.entries[0].run_at.minute
        last_min = plan.entries[-1].run_at.hour * 60 + plan.entries[-1].run_at.minute
        assert test_settings.digest.window_start_minutes <= first_min <= (
            test_settings.digest.window_start_minutes + test_settings.digest.edge_jitter_minutes
        )
        assert (
            test_settings.digest.window_end_minutes - test_settings.digest.edge_jitter_minutes
        ) <= last_min <= test_settings.digest.window_end_minutes
        for prev_e, next_e in zip(plan.entries, plan.entries[1:], strict=False):
            gap_min = int((next_e.run_at - prev_e.run_at).total_seconds() // 60)
            assert gap_min >= test_settings.digest.min_gap_minutes

    fake_redis = FakeRedis(decode_responses=False)
    store = DailyPlanStore(fake_redis, tz=test_settings.tz)
    now_local = datetime(2026, 12, 25, 10, 0, tzinfo=test_settings.tz)

    added, err1 = await store.edit_plan(
        plan_date=plan_date,
        action="add",
        now_local=now_local,
        registered_ids=registered,
        time_hhmm="20:30",
        modifier_ids=["nickname", "weather_tomorrow"],
    )
    assert err1 is None and added is not None and len(added.entries) == 1

    moved, err2 = await store.edit_plan(
        plan_date=plan_date,
        action="reschedule",
        now_local=now_local,
        registered_ids=registered,
        index=1,
        time_hhmm="21:15",
    )
    assert err2 is None and moved is not None and moved.entries[0].run_at.strftime("%H:%M") == "21:15"

    _, err_past = await store.edit_plan(
        plan_date=plan_date,
        action="reschedule",
        now_local=now_local,
        registered_ids=registered,
        index=1,
        time_hhmm="09:00",
    )
    assert err_past is not None

    removed, err3 = await store.edit_plan(
        plan_date=plan_date,
        action="remove",
        now_local=now_local,
        registered_ids=registered,
        index=1,
    )
    assert err3 is None and removed is not None and len(removed.entries) == 0
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_chat_agent_edit_daily_plan_syncs_scheduler(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """`edit_daily_plan` persists edits to Redis and invokes `sync_plan_cb` immediately."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "chat_agent.md").write_text("Chat agent system prompt", encoding="utf-8")

    fake_redis = FakeRedis(decode_responses=False)
    plan_store = DailyPlanStore(fake_redis, tz=test_settings.tz)
    synced: list[DailyPlan] = []

    async def _on_sync(updated: DailyPlan) -> None:
        synced.append(updated)

    now_local = datetime.now(test_settings.tz)
    candidate_dt = now_local + timedelta(minutes=30)
    future_hhmm = "23:59" if candidate_dt.date() != now_local.date() else candidate_dt.strftime("%H:%M")
    step: list[int] = []

    async def fake_complete(
        *,
        messages: list[ChatMessage],
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        _ = messages, tools
        step.append(1)
        if len(step) == 1:
            return LlmResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    LlmToolCall(
                        call_id="p1",
                        name="edit_daily_plan",
                        arguments={
                            "action": "add",
                            "time_hhmm": future_hhmm,
                            "modifier_ids": ["nickname", "notes"],
                        },
                        raw_arguments="{}",
                    ),
                ),
            )
        return LlmResponse(content=f"Добавил выпуск на {future_hhmm}.", finish_reason="stop", tool_calls=())

    mock_llm = MagicMock(spec=OpenWebUiClient)
    mock_llm.complete = AsyncMock(side_effect=fake_complete)
    agent = ChatAgentService(
        llm_client=mock_llm,
        prompt_loader=PromptLoader(prompts_dir),
        openweather_client=MagicMock(spec=OpenWeatherClient),
        settings=test_settings,
        daily_plan_store=plan_store,
        sync_plan_cb=_on_sync,
        registered_modifier_ids=frozenset(test_settings.digest.modifiers.keys()),
    )

    async with db_manager.session_factory() as session:
        admin = await UserRepository(session).create(
            telegram_id=9005,
            username="admin_plan",
            full_name="Admin",
            lang="ru",
            role=UserRole.ADMIN,
            is_authorized=True,
        )
        await session.commit()
        reply = await agent.handle_message(text="Добавь выпуск", user=admin, session=session, lang="ru")
        assert reply.mutated is True

    assert len(synced) == 1
    assert synced[0].entries[0].run_at.strftime("%H:%M") == future_hhmm
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_msg_chat_agent_sends_both_weather_card_and_text_reply(
    test_settings: Settings,
) -> None:
    """When chat agent returns both `weather_snapshot` and `text`, both cards are delivered."""
    snap = WeatherSnapshot(
        label="Москва",
        city_name="Москва",
        temp_c=-3,
        feels_like_c=-7,
        wind_speed_ms=4,
        wind_advice_key="calm",
        description="снег",
        humidity_pct=80,
        pressure_hpa=1012,
        sunrise_utc=datetime(2026, 12, 28, 5, 55, tzinfo=UTC),
        sunset_utc=datetime(2026, 12, 28, 13, 0, tzinfo=UTC),
        daylight_hm="7 ч 05 мин",
    )
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_chat_action = AsyncMock(return_value=True)

    mock_msg = MagicMock()
    mock_msg.text = "Запомни экзамен и скажи погоду"
    mock_msg.bot = mock_bot
    mock_msg.chat.id = 4242

    mock_agent = MagicMock(spec=ChatAgentService)
    mock_agent.handle_message = AsyncMock(
        return_value=ChatAgentReply(
            text="Заметку сохранил, и вот погода!",
            weather_snapshot=snap,
        )
    )

    l10n = load_lexicon(Path("locales"), languages=("ru",), default_language="ru").get("ru")
    mock_responder = MagicMock()
    mock_responder.lang = "ru"
    mock_responder.l10n = l10n
    mock_responder.send_card = AsyncMock()

    await msg_chat_agent(
        mock_msg,
        session=MagicMock(),
        settings=test_settings,
        user=MagicMock(),
        chat_agent=mock_agent,
        responder=mock_responder,
    )

    assert mock_responder.send_card.await_count == 2
    first_text = mock_responder.send_card.await_args_list[0].args[0]
    second_text = mock_responder.send_card.await_args_list[1].args[0]
    assert "Москва" in first_text
    assert second_text == "Заметку сохранил, и вот погода!"


@pytest.mark.asyncio
async def test_msg_chat_agent_llm_error_uses_chat_agent_error_lexicon(
    test_settings: Settings,
) -> None:
    """`LlmClientError` in chat agent renders `chat_agent_error` instead of `weather_error`."""
    mock_bot = MagicMock(spec=Bot)
    mock_bot.send_chat_action = AsyncMock(return_value=True)

    mock_msg = MagicMock()
    mock_msg.text = "Привет"
    mock_msg.bot = mock_bot
    mock_msg.chat.id = 4242

    mock_agent = MagicMock(spec=ChatAgentService)
    mock_agent.handle_message = AsyncMock(
        side_effect=LlmClientError("OpenWebUI request failed: ReadTimeout")
    )

    l10n = load_lexicon(Path("locales"), languages=("ru",), default_language="ru").get("ru")
    mock_responder = MagicMock()
    mock_responder.lang = "ru"
    mock_responder.l10n = l10n
    mock_responder.show_screen = AsyncMock()

    await msg_chat_agent(
        mock_msg,
        session=MagicMock(),
        settings=test_settings,
        user=MagicMock(),
        chat_agent=mock_agent,
        responder=mock_responder,
    )

    mock_responder.show_screen.assert_awaited_once()
    assert mock_responder.show_screen.await_args.args[0] == l10n.sunshine.chat_agent_error
