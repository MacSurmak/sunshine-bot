"""Unit tests covering sunshine-bot v2/v3 features: zero-sign formatting, evening forecasts,
unified city telemetry, Zipf rarity bell curve, dry-run slot time, and admin traces."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from bot_core.application.city_telemetry import collect_unified_weather_context
from bot_core.application.digest_service import DigestService
from bot_core.application.digest_trace import (
    ShortlistBatchRecord,
    TraceSnapshot,
    format_admin_trace_html,
)
from bot_core.application.pipeline import (
    GeoTarget,
    ModifierRegistry,
    SubagentRunner,
)
from bot_core.application.pipeline.core_modifiers import (
    NotesModifier,
    SavedPlacesModifier,
    WeatherModifier,
)
from bot_core.application.pipeline.subagent import SubagentError
from bot_core.application.pipeline.thematic_modifiers import (
    EarthNewsModifier,
    ImmichMemoryModifier,
    ThisDayInHistoryModifier,
    WorldCityModifier,
)
from bot_core.config.settings import Settings
from bot_core.domain.enums import UserRole
from bot_core.domain.formatting import (
    format_climate_comparison,
    format_signed_float,
    format_signed_int,
    format_temp_c,
)
from bot_core.infrastructure.clients.geo import WorldCity, WorldCityCatalog
from bot_core.infrastructure.clients.immich import ImmichClient
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmResponse,
    LlmToolCall,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.clients.modifiers import (
    ClimateAnomalyClient,
    ClimateAnomalySnapshot,
)
from bot_core.infrastructure.clients.openalex import OpenAlexClient
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    TomorrowForecast,
    WeatherSnapshot,
)
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.db.repos.user_repo import UserRepository
from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    _compute_familiarity,
    load_nickname_space,
)
from bot_core.infrastructure.prompts.loader import PromptLoader
from bot_core.lexicon.loader import LexiconRegistry
from bot_core.presentation.messaging.screen_manager import ScreenManager


def _build_synthetic_space(tmp_path: Path, count: int = 60) -> NicknameSpace:
    """Builds a minimal valid `.npz` nickname space for offline tests."""
    rng = np.random.default_rng(7)
    words = np.array([f"word{i:03d}" for i in range(count)], dtype="<U16")
    lemmas = words.copy()
    gender = np.zeros(count, dtype=np.int8)
    number = np.zeros(count, dtype=np.int8)
    is_indecl = np.zeros(count, dtype=np.bool_)
    zipf = np.full(count, 2.7, dtype=np.float32)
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


def test_formatting_never_emits_signed_zero() -> None:
    """Zero temperatures and deltas must never carry a leading `+` or `-` sign."""
    assert format_signed_int(0) == "0"
    assert format_signed_int(5) == "+5"
    assert format_signed_int(-3) == "-3"
    assert format_signed_float(-0.04, decimals=1) == "0.0"
    assert format_signed_float(0.0, decimals=0) == "0"
    assert format_temp_c(0) == "0°C"
    assert format_temp_c(-0.02, decimals=1) == "0.0°C"
    assert format_temp_c(4) == "+4°C"
    assert format_temp_c(-12) == "-12°C"
    assert "ровно" in format_climate_comparison(0.01)
    assert "+3.2°C, теплее" in format_climate_comparison(3.2)


def test_zipf_familiarity_bell_curve_prefers_vivid_rare_words() -> None:
    """Gaussian familiarity peaks at rare-but-known Zipf (~2.65) and penalizes clichés."""
    scores = _compute_familiarity(np.array([0.8, 2.65, 4.8], dtype=np.float32))
    assert float(scores[1]) > 0.95
    assert float(scores[1]) > float(scores[2])
    assert float(scores[1]) > float(scores[0])
    assert float(scores[2]) < 0.0


@pytest.mark.asyncio
async def test_openweather_tomorrow_forecast_aggregates_local_next_day() -> None:
    """Aggregates 3-hour OpenWeather forecast entries strictly for tomorrow's local date."""
    target = date(2026, 12, 21)
    payload = {
        "city": {
            "name": "Москва",
            "coord": {"lat": 55.75, "lon": 37.61},
            "timezone": 10800,
            "sunrise": 1766296800,
            "sunset": 1766322000,
        },
        "list": [
            {
                "dt": int(datetime(2026, 12, 20, 18, 0, tzinfo=UTC).timestamp()),
                "main": {"temp": -10.0, "feels_like": -15.0, "humidity": 90, "pressure": 1010},
                "wind": {"speed": 12.0},
                "weather": [{"description": "метель"}],
                "pop": 0.9,
            },
            {
                "dt": int(datetime(2026, 12, 21, 0, 0, tzinfo=UTC).timestamp()),
                "main": {"temp": -2.0, "feels_like": -6.0, "humidity": 84, "pressure": 1015},
                "wind": {"speed": 3.0},
                "weather": [{"description": "пасмурно"}],
                "pop": 0.2,
            },
            {
                "dt": int(datetime(2026, 12, 21, 9, 0, tzinfo=UTC).timestamp()),
                "main": {"temp": 0.2, "feels_like": -3.0, "humidity": 76, "pressure": 1016},
                "wind": {"speed": 5.0},
                "weather": [{"description": "небольшой снег"}],
                "pop": 0.65,
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/data/2.5/forecast"
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        owm = OpenWeatherClient(http_client=client, api_key=SecretStr("test-key"))
        forecast = await owm.get_tomorrow_forecast_by_coords(
            lat=55.75,
            lon=37.61,
            target_date=target,
            label="МГУ",
        )

    assert forecast.temp_min_c == -2
    assert forecast.temp_max_c == 0
    assert forecast.pop_pct == 65
    assert forecast.description == "небольшой снег"
    line = forecast.to_prompt_line()
    assert "+0°C" not in line
    assert "0°C" in line
    assert "прогноз на завтра" in line


@pytest.mark.asyncio
async def test_unified_city_telemetry_fetches_climate_anomaly_for_every_city() -> None:
    """ALL GeoTargets (saved + world_city + immich) receive equal weather, AQI, and ERA5 norm."""
    targets = (
        GeoTarget(label="МГУ", lat=55.70, lon=37.53, query_city=None, role="current", source_modifier="saved_places"),
        GeoTarget(label="Ноябрьск", lat=63.20, lon=75.45, query_city=None, role="saved", source_modifier="saved_places"),
        GeoTarget(label="Рейкьявик", lat=64.15, lon=-21.94, query_city=None, role="world_city", source_modifier="world_city"),
        GeoTarget(label="Сочи", lat=43.58, lon=39.72, query_city=None, role="immich_memory", source_modifier="immich_memory"),
    )

    mock_weather = MagicMock(spec=OpenWeatherClient)

    async def fake_by_coords(*, lat: float, lon: float, label: str, lang: str = "ru") -> WeatherSnapshot:
        _ = lang
        return WeatherSnapshot(
            label=label,
            city_name=label,
            temp_c=0,
            feels_like_c=-3,
            wind_speed_ms=4,
            wind_advice_key="calm",
            description="снег",
            humidity_pct=80,
            pressure_hpa=1012,
            sunrise_utc=None,
            sunset_utc=None,
            daylight_hm="7 ч 00 мин",
            lat=lat,
            lon=lon,
        )

    mock_weather.get_by_coords = AsyncMock(side_effect=fake_by_coords)
    mock_weather.get_air_quality = AsyncMock(return_value="отличный (AQI 1/5)")

    mock_climate = MagicMock(spec=ClimateAnomalyClient)
    mock_climate.get_temperature_anomaly = AsyncMock(
        return_value=ClimateAnomalySnapshot(
            normal_temp_c=-6.4,
            current_temp_c=0.0,
            delta_c=6.4,
            sample_days=210,
            period_label="1991–2020",
        )
    )

    ctx = await collect_unified_weather_context(
        targets=targets,
        forecast_tomorrow=False,
        local_today=date(2026, 12, 20),
        weather_client=mock_weather,
        geo_client=None,
        climate_client=mock_climate,
    )
    assert len(ctx.all_cities) == 4
    assert mock_weather.get_air_quality.await_count == 4
    assert mock_climate.get_temperature_anomaly.await_count == 4
    prompt_text = "\n".join(ctx.format_prompt_lines())
    assert "+0°C" not in prompt_text
    assert "Рейкьявик" in prompt_text
    assert "Сочи" in prompt_text


def test_evening_modifier_selection_excludes_morning_ids() -> None:
    """Evening slot selection avoids all modifiers already used in today's morning digest."""
    city = WorldCity(
        geoname_id=1,
        name="Ushuaia",
        country_code="AR",
        lat=-54.80,
        lon=-68.30,
        population=80000,
        elevation_m=23,
    )
    registry = ModifierRegistry(
        [
            WorldCityModifier(world_cities=WorldCityCatalog({"AR": (city,)})),
            ImmichMemoryModifier(immich_client=MagicMock(spec=ImmichClient), album_id="album-1"),
            EarthNewsModifier(openalex_client=MagicMock(spec=OpenAlexClient)),
            ThisDayInHistoryModifier(),
        ]
    )
    morning_used = frozenset({"world_city", "earth_news"})
    picked = registry.select_for_slot(
        required=(),
        random_pool=("world_city", "immich_memory", "earth_news", "this_day_in_history"),
        random_min=2,
        random_max=2,
        recent_sets=(morning_used,),
        exclude_ids=morning_used,
    )
    assert len(picked) == 2
    assert frozenset(picked).isdisjoint(morning_used)


@pytest.mark.asyncio
async def test_scheduled_evening_sends_admin_trace_only_to_admin_and_test_uses_slot_time(
    tmp_path: Path,
    db_manager: DatabaseManager,
    test_settings: Settings,
    test_lexicon: LexiconRegistry,
) -> None:
    """Scheduled evening sends trace ONLY to admin; dry-run test uses slot time and writes 0 DB rows."""
    prompts_dir = tmp_path / "prompts_v3"
    prompts_dir.mkdir()
    (prompts_dir / "composer.md").write_text("Composer prompt", encoding="utf-8")
    space = _build_synthetic_space(tmp_path)

    async with db_manager.session_factory() as session:
        user_repo = UserRepository(session)
        await user_repo.create(
            telegram_id=1001,
            username="admin_u",
            full_name="Admin",
            role=UserRole.ADMIN,
            lang="ru",
            is_authorized=True,
        )
        await user_repo.create(
            telegram_id=1002,
            username="arina",
            full_name="Арина",
            role=UserRole.USER,
            lang="ru",
            is_authorized=True,
        )
        await SunshineRepository(session).add_place(
            name="МГУ",
            query_city=None,
            lat=55.70,
            lon=37.53,
            is_current=True,
        )
        await session.commit()

    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_tomorrow_forecast_by_coords = AsyncMock(
        return_value=TomorrowForecast(
            label="МГУ",
            city_name="Москва",
            target_date=date(2026, 12, 21),
            temp_min_c=-4,
            temp_max_c=0,
            temp_mean_c=-2.0,
            feels_like_min_c=-8,
            feels_like_max_c=-3,
            wind_max_ms=5,
            humidity_avg_pct=80,
            pop_pct=40,
            description="снег",
            daylight_hm="7 ч 00 мин",
            lat=55.70,
            lon=37.53,
        )
    )
    mock_weather.get_air_quality = AsyncMock(return_value="отличный (AQI 1/5)")

    seen_prompts: list[str] = []

    async def fake_complete(
        messages: list[ChatMessage],
        *,
        tools: list[ToolSchema] | None = None,
    ) -> LlmResponse:
        del tools
        if len(messages) == 2:
            seen_prompts.append(str(messages[1]["content"]))
            return LlmResponse(
                content="",
                tool_calls=(LlmToolCall(call_id="c1", name="get_nickname_candidates", arguments={}, raw_arguments="{}"),),
                finish_reason="tool_calls",
            )
        return LlmResponse(
            content="",
            tool_calls=(
                LlmToolCall(
                    call_id="c2",
                    name="submit_digest",
                    arguments={
                        "base_word": "word001",
                        "display_word": "word001",
                        "html_text": (
                            "Добрый вечер, <b>word001</b>! Завтра в Москве обещают мягкую зимнюю погоду "
                            "до 0°C и лёгкий снег.\n\n[[section:weather_table]]"
                        ),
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
    mock_screen.send_rich_notice = AsyncMock(return_value=MagicMock(message_id=501))
    mock_screen.send_notice = AsyncMock()

    prompt_loader = PromptLoader(prompts_dir)
    registry = ModifierRegistry(
        [
            SavedPlacesModifier(),
            NotesModifier(),
            WeatherModifier(forecast_tomorrow=False, weather_client=mock_weather),
            WeatherModifier(forecast_tomorrow=True, weather_client=mock_weather),
            EarthNewsModifier(openalex_client=MagicMock(spec=OpenAlexClient)),
            ThisDayInHistoryModifier(),
        ]
    )
    service = DigestService(
        session_factory=db_manager.session_factory,
        llm_client=mock_llm,
        prompt_loader=prompt_loader,
        screen_manager=mock_screen,
        settings=test_settings,
        registry=registry,
        subagent_runner=MagicMock(
            spec=SubagentRunner,
            run=AsyncMock(side_effect=SubagentError("disabled in evening test")),
        ),
        nickname_space=space,
    )

    # 1. Dry-run evening test uses configured 20:30 slot time and writes 0 DB rows
    test_res = await service.generate_test_digest(1001, slot_id="evening")
    assert test_res.digest_id is None
    assert test_res.slot_time_label == "20:30"
    assert "20:30" in seen_prompts[0]
    assert "прогноз на завтра" in seen_prompts[0]
    assert mock_screen.send_rich_notice.await_count == 1
    async with db_manager.session_factory() as session:
        assert await SunshineRepository(session).list_recent_digests(limit=5) == []

    # 2. Admin trace HTML includes expandable blockquote with all offered words
    trace_html = format_admin_trace_html(
        l10n=test_lexicon.get("ru"),
        slot_label="Вечерний",
        is_test=True,
        base_word="word001",
        display_word="word001",
        word_source="explore",
        trace=TraceSnapshot(
            elapsed_sec=12,
            steps=("• <code>1с</code> · Шаг 1",),
            shortlist_batches=(
                ShortlistBatchRecord(batch_index=1, items=(("word001", "explore"), ("word002", "taste"))),
            ),
        ),
        slot_time_label="20:30",
    )
    assert "<blockquote expandable>" in trace_html
    assert "<b>word001</b> [E]" in trace_html
    assert "word002 [T]" in trace_html

    # 3. Scheduled evening broadcast sends Rich Message to both users (plain nav kb, no nickname ratings),
    # and sends trace ONLY to admin (1001) cleanly omitting the nickname line and shortlist blockquote
    await service.run_scheduled_digest("evening")
    assert mock_screen.send_rich_notice.await_count == 3  # 1 dry-run + 2 prod recipients
    prod_kb = mock_screen.send_rich_notice.await_args.kwargs["reply_markup"]
    prod_cbs = [btn.callback_data for row in prod_kb.inline_keyboard for btn in row]
    assert not any(cb and cb.startswith("react:") for cb in prod_cbs)
    assert mock_screen.send_notice.await_count == 1
    assert mock_screen.send_notice.await_args.kwargs["chat_id"] == 1001
    trace_text = mock_screen.send_notice.await_args.kwargs["text"]
    assert "<blockquote expandable>" not in trace_text
    assert "Слово:" not in trace_text
