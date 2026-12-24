"""Tests for zero-slash-commands invariant, PinnedNicknameStore, and ChatAgentService."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from aiogram import Bot
from fakeredis.aioredis import FakeRedis

from bot_core.application.chat_agent import ChatAgentReply, ChatAgentService
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.pipeline.artifacts import COMPOSER_BRIEFS, NICKNAME_SELECTIONS
from bot_core.application.pipeline.bus import ArtifactBus
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.core_modifiers import NicknameModifier, PetNameModifier
from bot_core.application.pipeline.subagent import SubagentRunner
from bot_core.config.settings import Settings
from bot_core.domain.models import UserRole
from bot_core.infrastructure.clients.embedder import EmbedderClient
from bot_core.infrastructure.clients.llm import ChatMessage, LlmResponse, LlmToolCall, OpenWebUiClient, ToolSchema
from bot_core.infrastructure.clients.openweather import OpenWeatherClient, WeatherSnapshot
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpaceStore,
    load_nickname_space,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.presentation.handlers.sunshine import msg_chat_agent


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
    for py_file in sorted(handlers_dir.glob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        if "Command(" in content:
            offenders.append(py_file.name)
    assert offenders == [], f"Found forbidden slash Command(...) handlers in: {offenders}"


@pytest.mark.asyncio
async def test_pinned_nickname_store_next_and_date_lifecycle() -> None:
    """`next` is one-shot and takes precedence over date-scoped pins; `date` persists all day."""
    fake_redis = FakeRedis(decode_responses=False)
    store = PinnedNicknameStore(fake_redis)  # type: ignore[arg-type]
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
    """Active pinned nickname bypasses LLM subagent in NicknameModifier and random draw in PetNameModifier."""
    fake_redis = FakeRedis(decode_responses=False)
    store = PinnedNicknameStore(fake_redis)  # type: ignore[arg-type]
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
    assert ctx1.bus.get(NICKNAME_SELECTIONS) == ()
    briefs1 = ctx1.bus.get(COMPOSER_BRIEFS)
    assert len(briefs1) == 1
    assert "пусяндрий" in briefs1[0].body

    ctx2 = _ctx()
    pet_mod = PetNameModifier(pinned_store=store)
    await pet_mod.run(ctx2)
    briefs2 = ctx2.bus.get(COMPOSER_BRIEFS)
    assert len(briefs2) == 1
    assert "пусяндрий" in briefs2[0].body
    subagent.run.assert_not_awaited()
    await fake_redis.aclose()


@pytest.mark.asyncio
async def test_chat_agent_admin_adds_pet_name_embeds_and_pins_tomorrow(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
) -> None:
    """Admin natural-language message triggers add_pet_names (with embedding) + pin_nickname(tomorrow)."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "chat_agent.md").write_text("Chat agent system prompt", encoding="utf-8")

    space_path = tmp_path / "space.npz"
    _write_minimal_space(space_path, ["солнышко"], [[1.0, 0.0]])
    space_store = NicknameSpaceStore(path=space_path, space=load_nickname_space(space_path))
    fake_redis = FakeRedis(decode_responses=False)
    pinned_store = PinnedNicknameStore(fake_redis)  # type: ignore[arg-type]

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
                        name="add_pet_names",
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
        pet_items = await SunshineRepository(session).list_active_pet_names()
        assert [p.word for p in pet_items] == ["пусяндрий"]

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

    assert "add_pet_names" not in seen_tool_names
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
