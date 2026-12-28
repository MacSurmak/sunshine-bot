"""Offline unit and integration tests for sunshine-bot infrastructure layer.

Responsibility:
    Verifies SunshineRepository (digests, reactions, favorites pagination, 3-day
    shortlist cooldown, active notes), OpenWeatherClient (coords, cities, 404,
    all 4 wind tiers from botRW_weather.py), OpenWebUiClient (tool_calls,
    zero temperature override), and
    pure-numpy NicknameSpace blind sampling.

Dependencies:
    datetime, json, pathlib, httpx, numpy, pydantic, pytest, bot_core.*.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from bot_core.domain.formatting import JsonValue
from bot_core.domain.models import User
from bot_core.domain.sunshine import DigestReaction
from bot_core.infrastructure.clients.geo import (
    WORLD_CITY_H3_RESOLUTION,
    WorldCity,
    WorldCityCatalog,
    city_h3_cell,
    pick_least_used,
)
from bot_core.infrastructure.clients.llm import (
    LlmClientError,
    OpenWebUiClient,
    make_tool_result_message,
)
from bot_core.infrastructure.clients.openweather import (
    OpenWeatherClient,
    WeatherNotFoundError,
    classify_wind_advice_key,
)
from bot_core.infrastructure.clients.searxng import SearxngClient, SearxngClientError
from bot_core.infrastructure.db.engine import DatabaseManager
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import (
    RATING_WEIGHTS,
    SOURCE_EXPLORE,
    SOURCE_TASTE,
    ReactionRecord,
    SamplerState,
    load_nickname_space,
    make_sampler_config,
    sample_blind_shortlist,
)


@pytest.mark.asyncio
async def test_sunshine_repository_digests_favorites_shortlists_and_notes(
    db_manager: DatabaseManager,
) -> None:
    """Verifies CRUD, reaction updates, favorite pagination, shortlist cooldown, and notes."""
    async with db_manager.session_factory() as session:
        user = User(telegram_id=777001, username="arina", full_name="Arina")
        session.add(user)
        await session.flush()

        repo = SunshineRepository(session)
        d1 = await repo.create_digest(
            slot_id="morning",
            base_word="черника",
            display_word="черника",
            word_source=SOURCE_TASTE,
            html_text="<b>Доброе утро, черника!</b>",
            weather_json="{}",
        )
        d2 = await repo.create_digest(
            slot_id="morning",
            base_word="мамонт",
            display_word="мамонт",
            word_source=SOURCE_EXPLORE,
            html_text="<b>Доброе утро, мамонт!</b>",
            weather_json="{}",
        )
        await repo.set_reaction(d1.id, DigestReaction.RATE_5, RATING_WEIGHTS["5"])
        await repo.set_reaction(d2.id, DigestReaction.RATE_1, RATING_WEIGHTS["1"])

        recent = await repo.list_recent_digests(limit=5)
        assert len(recent) == 2

        favs, total_favs = await repo.list_favorites_page(offset=0, limit=5)
        assert total_favs == 1
        assert favs[0].base_word == "черника"

        today = date(2026, 12, 16)
        await repo.log_shortlist(today - timedelta(days=1), ["альфа", "бета"])
        await repo.log_shortlist(today - timedelta(days=5), ["старое"])
        cooldown_words = await repo.get_recent_shortlist_words(ref_date=today, cooldown_days=3)
        assert cooldown_words == {"альфа", "бета"}

        n_tomorrow = await repo.create_note(
            author_telegram_id=123,
            raw_text="завтра в 14:30 предзащита",
            summary="Предзащита курсовой",
            event_date=today + timedelta(days=1),
            event_time=time(14, 30),
            expires_at=datetime(2026, 12, 18, 0, 0, tzinfo=UTC),
        )
        await repo.create_note(
            author_telegram_id=123,
            raw_text="через месяц поездка",
            summary="Поездка",
            event_date=today + timedelta(days=30),
            event_time=None,
            expires_at=None,
        )
        relevant = await repo.list_relevant_notes(
            ref_date=today,
            horizon_days=2,
            now_utc=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
        )
        assert [n.id for n in relevant] == [n_tomorrow.id]
        assert await repo.mark_note_done(n_tomorrow.id) is True
        assert await repo.list_relevant_notes(ref_date=today, horizon_days=2) == []


@pytest.mark.asyncio
async def test_openweather_client_coords_city_404_and_wind_tiers() -> None:
    """Verifies hyperlocal coords, city lookup, 404 error, and botRW_weather wind tiers."""
    assert classify_wind_advice_key(4) == "calm"
    assert classify_wind_advice_key(7) == "breezy"
    assert classify_wind_advice_key(15) == "strong"
    assert classify_wind_advice_key(22) == "storm"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("q") == "НесуществующийГород":
            return httpx.Response(404, json={"cod": "404", "message": "city not found"})
        return httpx.Response(
            200,
            json={
                "name": "Москва",
                "main": {"temp": -5.6, "feels_like": -10.8, "humidity": 82, "pressure": 1012},
                "wind": {"speed": 7.2},
                "weather": [{"description": "небольшой снег"}],
                "sys": {"sunrise": 1765864200, "sunset": 1765889400},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenWeatherClient(http_client, SecretStr("owm-secret"))
        msu = await client.get_by_coords(lat=55.7029, lon=37.5308, label="ГЗ МГУ")
        assert msu.label == "ГЗ МГУ"
        assert msu.temp_c == -6
        assert msu.feels_like_c == -11
        assert msu.wind_speed_ms == 7
        assert msu.wind_advice_key == "breezy"
        assert msu.daylight_hm == "7 ч 00 мин"
        assert "ГЗ МГУ: -6°C" in msu.to_prompt_line()

        with pytest.raises(WeatherNotFoundError):
            await client.get_by_city("НесуществующийГород")


@pytest.mark.asyncio
async def test_openwebui_client_preserves_defaults_and_handles_tool_calls() -> None:
    """Verifies OpenWebUI payload omits temperature and handles native tool_calls."""
    captured_payloads: list[dict[str, JsonValue]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_nickname_candidates",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenWebUiClient(
            http_client,
            base_url="http://192.168.40.187:3000/api/chat/completions",
            api_key=SecretStr("sk-test"),
            model="qwen4-thinking",
        )
        resp = await client.complete(
            [{"role": "user", "content": "test"}],
            tools=[{"type": "function", "function": {"name": "get_nickname_candidates"}}],
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "get_nickname_candidates"

        sent = captured_payloads[0]
        assert "temperature" not in sent
        assert "features" not in sent
        assert "params" not in sent
        assert "files" not in sent

        tool_msg = make_tool_result_message("call_1", {"words": ["детонатор"]})
        assert tool_msg["role"] == "tool"
        assert resp.to_assistant_message()["role"] == "assistant"


def test_nickname_sampler_blind_shortlist(tmp_path: Path) -> None:
    """Verifies zero-pickle `.npz` loading and 15+15 blind shuffled shortlist sampling."""
    n_words = 80
    rng = np.random.default_rng(123)
    raw_e = rng.standard_normal((n_words, 16)).astype(np.float32)
    raw_e /= np.linalg.norm(raw_e, axis=1, keepdims=True)

    words = np.asarray([f"noun_{i}" for i in range(n_words)], dtype="<U28")
    space_path = tmp_path / "mini_space.npz"
    np.savez(
        space_path,
        words=words,
        lemmas=words,
        gender=np.zeros(n_words, dtype=np.int8),
        number=np.zeros(n_words, dtype=np.int8),
        is_indeclinable=np.zeros(n_words, dtype=np.bool_),
        zipf=np.full(n_words, 3.5, dtype=np.float16),
        E=raw_e.astype(np.float16),
        r_k=np.full(n_words, 0.2, dtype=np.float32),
        b_init=rng.standard_normal(n_words).astype(np.float32),
        mu=np.zeros(16, dtype=np.float32),
        w_pca=np.eye(16, dtype=np.float32),
        meta_json=np.asarray(
            json.dumps(
                {
                    "schema_version": "3.0",
                    "instruction_template": "Instruct: test\nQuery: {word}",
                    "csls_k": 5,
                }
            ),
            dtype="<U256",
        ),
    )

    space = load_nickname_space(space_path)
    cfg = make_sampler_config(taste_count=15, explore_count=15)
    state = SamplerState(
        shown_indices=(0, 1),
        shown_age_days=(2.0, 1.0),
        likes=(ReactionRecord(0, RATING_WEIGHTS["5"], 2.0),),
        dislikes=(ReactionRecord(1, 1.0, 1.0),),
        session_excluded=frozenset({2, 3}),
    )
    batch = sample_blind_shortlist(space, state, cfg, seed=42)
    assert len(batch.blind_words) == 30
    assert len(set(batch.blind_words)) == 30
    assert "noun_0" not in batch.blind_words
    assert "noun_1" not in batch.blind_words
    assert "noun_2" not in batch.blind_words
    taste_n = sum(1 for src in batch.source_by_word.values() if src == SOURCE_TASTE)
    explore_n = sum(1 for src in batch.source_by_word.values() if src == SOURCE_EXPLORE)
    assert taste_n == 15
    assert explore_n == 15


@pytest.mark.asyncio
async def test_searxng_client_parses_snippets_and_raises_on_http_error() -> None:
    """SearxngClient parses compact JSON snippets and fails fast on HTTP errors."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("q") == "fail":
            return httpx.Response(503, text="backend unavailable")
        assert request.url.path == "/search"
        assert request.url.params.get("format") == "json"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "ESA CryoSat update",
                        "url": "https://example.org/cryosat",
                        "content": "  Antarctic ice sheet mapping   milestone.  ",
                    },
                    {"title": "", "url": "https://example.org/empty", "content": ""},
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = SearxngClient(http_client=http_client, base_url="http://searxng.local:8080/")
        hits = await client.search("cryosat antarctica", limit=3)
        assert len(hits) == 1
        assert hits[0].title == "ESA CryoSat update"
        assert hits[0].snippet == "Antarctic ice sheet mapping milestone."

        with pytest.raises(SearxngClientError):
            await client.search("fail")


def test_world_city_catalog_h3_spherical_hexes_and_least_used_selection() -> None:
    """WorldCityCatalog indexes on spherical H3 cells and applies 3-level least-used selection."""
    rome = WorldCity(1, "Rome", "IT", 41.9028, 12.4964, 2873000, 21)
    ostia = WorldCity(2, "Ostia", "IT", 41.7320, 12.2768, 85000, 5)
    vatican = WorldCity(3, "Vatican City", "VA", 41.9029, 12.4534, 800, 75)
    tromso = WorldCity(4, "Tromso", "NO", 69.65, 18.96, 77000, 12)
    kyoto = WorldCity(5, "Kyoto", "JP", 35.01, 135.77, 1465000, 50)

    rome_hex = city_h3_cell(rome.lat, rome.lon)
    assert city_h3_cell(ostia.lat, ostia.lon) == rome_hex
    assert city_h3_cell(vatican.lat, vatican.lon) == rome_hex
    tromso_hex = city_h3_cell(tromso.lat, tromso.lon)
    kyoto_hex = city_h3_cell(kyoto.lat, kyoto.lon)
    assert len({rome_hex, tromso_hex, kyoto_hex}) == 3

    catalog = WorldCityCatalog(
        {
            "IT": (rome, ostia),
            "VA": (vatican,),
            "NO": (tromso,),
            "JP": (kyoto,),
        }
    )
    assert catalog.h3_resolution == WORLD_CITY_H3_RESOLUTION
    assert catalog.hex_count == 3

    # Level 1: unvisited H3 hexagon wins deterministically.
    picked_hex = catalog.pick_random_city(hex_counts={rome_hex: 1, kyoto_hex: 1})
    assert picked_hex == tromso

    # Level 2: inside a shared border/enclave hex, least-used country (Vatican) wins over Italy.
    picked_country = catalog.pick_random_city(
        hex_counts={tromso_hex: 2, kyoto_hex: 2, rome_hex: 1},
        country_counts={"IT": 1},
    )
    assert picked_country == vatican

    # Level 3: inside the same (hex, country), least-used settlement wins.
    picked_city = catalog.pick_random_city(
        hex_counts={tromso_hex: 2, kyoto_hex: 2, rome_hex: 1},
        country_counts={"IT": 1, "VA": 2},
        city_counts={str(rome.geoname_id): 1},
    )
    assert picked_city == ostia

    with pytest.raises(ValueError, match="at least one candidate"):
        pick_least_used([], {})


@pytest.mark.asyncio
async def test_openwebui_client_retries_once_on_timeout_and_names_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenWebUiClient retries once on transient ReadTimeout and names exception type on exhaustion."""
    sleep_mock = AsyncMock()
    monkeypatch.setattr("bot_core.infrastructure.clients.llm.asyncio.sleep", sleep_mock)

    attempts: list[int] = []

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("", request=request)
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler)) as http_client:
        client = OpenWebUiClient(
            http_client,
            base_url="http://192.168.40.187:3000/api/chat/completions",
            api_key=SecretStr("sk-test"),
            model="qwen4-thinking",
        )
        resp = await client.complete([{"role": "user", "content": "ping"}])
        assert resp.content == "ok"
        assert len(attempts) == 2
        sleep_mock.assert_awaited_once_with(2.0)

    fail_attempts: list[int] = []

    def always_timeout(request: httpx.Request) -> httpx.Response:
        fail_attempts.append(1)
        raise httpx.ReadTimeout("", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(always_timeout)) as http_client:
        client = OpenWebUiClient(
            http_client,
            base_url="http://192.168.40.187:3000/api/chat/completions",
            api_key=SecretStr("sk-test"),
            model="qwen4-thinking",
        )
        with pytest.raises(LlmClientError, match="ReadTimeout"):
            await client.complete([{"role": "user", "content": "ping"}])
        assert len(fail_attempts) == 2


def test_nickname_sampler_scales_amplitude_for_rating_4_vs_5(tmp_path: Path) -> None:
    """A lone rating-4 reaction pulls strictly weaker than a lone rating-5 reaction."""
    rng = np.random.default_rng(7)
    n_words = 60
    dim = 16
    raw_e = rng.standard_normal((n_words, dim)).astype(np.float32)
    raw_e /= np.linalg.norm(raw_e, axis=1, keepdims=True)
    words = np.asarray([f"noun_{i}" for i in range(n_words)], dtype="<U32")
    space_path = tmp_path / "amp_space.npz"
    np.savez(
        space_path,
        words=words,
        lemmas=words,
        gender=np.zeros(n_words, dtype=np.int8),
        number=np.zeros(n_words, dtype=np.int8),
        is_indeclinable=np.zeros(n_words, dtype=np.bool_),
        zipf=np.full(n_words, 3.0, dtype=np.float32),
        E=raw_e.astype(np.float16),
        r_k=np.full(n_words, 0.1, dtype=np.float32),
        b_init=np.zeros(n_words, dtype=np.float32),
        mu=np.zeros(dim, dtype=np.float32),
        w_pca=np.eye(dim, dtype=np.float32),
        meta_json=np.asarray(
            json.dumps(
                {
                    "schema_version": "3.0",
                    "instruction_template": "Instruct: test\nQuery: {word}",
                    "csls_k": 5,
                }
            ),
            dtype="<U256",
        ),
    )
    space = load_nickname_space(space_path)
    cfg = make_sampler_config(taste_count=10, explore_count=10)
    state_4 = SamplerState(
        shown_indices=(0,),
        shown_age_days=(1.0,),
        likes=(ReactionRecord(0, RATING_WEIGHTS["4"], 1.0),),
        dislikes=(),
        session_excluded=frozenset(),
    )
    state_5 = SamplerState(
        shown_indices=(0,),
        shown_age_days=(1.0,),
        likes=(ReactionRecord(0, RATING_WEIGHTS["5"], 1.0),),
        dislikes=(),
        session_excluded=frozenset(),
    )
    batch_4 = sample_blind_shortlist(space, state_4, cfg, seed=11)
    batch_5 = sample_blind_shortlist(space, state_5, cfg, seed=11)
    max_abs_4 = max(abs(c.taste_score) for c in batch_4.candidates)
    max_abs_5 = max(abs(c.taste_score) for c in batch_5.candidates)
    assert max_abs_4 < max_abs_5

