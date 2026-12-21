"""Offline combat-grade tests for algorithmic digest modifiers and Phase 1 pre-fetch clients.

Responsibility:
    Verifies:
    1. 7-zone `classify_climate_zone` separating `POLAR_COLD` (Siberia/Alaska/Antarctica)
       from `NORDIC_MARITIME` (Gulf Stream coasts) and `include_polar_stations=True`.
    2. `ClimateAnomalyClient` 30-year Open-Meteo normal math, calendar year-wrap window,
       and per-instance memoization.
    3. `ImmichClient` metadata pagination, `shot_at` timestamp parsing, and JXL-to-JPEG transcoding.
    4. `ModifierOrchestrator` 2-3 modifier selection, DB-backed anti-repeat via `weather_json`,
       Immich same-day stay-point route clustering (~500 m), 4-stop Nominatim cap, anchor reuse,
       no-GPS chosen photo fallback, and fail-safe backfill.

Invariants:
    - 100% offline: uses `httpx.MockTransport` and mock clients with zero network access.

Dependencies:
    gzip, io, json, datetime, pathlib, unittest.mock, httpx, pytest, bot_core.*.

Extension Point:
    Add new modifier orchestration tests here when new `ModifierKind` variants are introduced.
"""

from __future__ import annotations

import gzip
import io
import json
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel, SecretStr

from bot_core.application.city_telemetry import UnifiedCityTelemetry, UnifiedWeatherContext
from bot_core.application.digest_trace import ProgressCallback
from bot_core.application.pipeline import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    HISTORY_TAGS,
    MEDIA_ASSETS,
    RICH_SECTIONS,
    ArtifactBus,
    GeoTarget,
    ModifierRegistry,
    PipelineContext,
    SubagentRunner,
    WeatherReport,
    parse_digest_history,
    run_modifier_dag,
)
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    EarthScienceSubagentOutput,
    HistorySubagentOutput,
    ImmichMemorySubagentOutput,
    WorldCitySubagentOutput,
)
from bot_core.application.pipeline.thematic_modifiers import (
    EarthNewsModifier,
    ImmichMemoryModifier,
    ThisDayInHistoryModifier,
    WorldCityModifier,
    cluster_day_stay_points,
)
from bot_core.infrastructure.clients.geo import (
    ClimateZone,
    WorldCity,
    WorldCityCatalog,
    classify_climate_zone,
    load_world_city_catalog,
)
from bot_core.infrastructure.clients.immich import ImmichAsset, ImmichClient, ImmichClientError
from bot_core.infrastructure.clients.llm import LlmClientError, detect_image_mime, make_user_message
from bot_core.infrastructure.clients.modifiers import (
    ClimateAnomalyClient,
    HistoricalDayWeather,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
from bot_core.infrastructure.clients.openalex import OpenAlexClient, OpenAlexPaper


def _make_mock_openalex() -> OpenAlexClient:
    paper = OpenAlexPaper(
        openalex_id="W123456789",
        doi="10.1038/s41561-026-00001-x",
        doi_url="https://doi.org/10.1038/s41561-026-00001-x",
        title="Arctic permafrost thaw rates under late-Holocene warming",
        publication_date="2026-11-12",
        journal="Nature Geoscience",
        authors=("A. Researcher", "B. Geographer"),
        cited_by_count=42,
        oa_url="",
        abstract="Satellite interferometry across 120 basins shows 14% faster thaw.",
    )
    client = MagicMock(spec=OpenAlexClient)
    client.search_papers = AsyncMock(return_value=(paper,))
    client.fetch_paper_by_doi = AsyncMock(return_value=paper)
    return client


def _make_stub_subagent() -> SubagentRunner:
    async def _fake_run(
        spec: SubagentSpec,
        *,
        user_prompt: str,
        images: tuple[bytes, ...] = (),
        on_step: ProgressCallback | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> BaseModel:
        _ = (user_prompt, images, on_step, on_llm_call)
        if spec.name == "world_city":
            return WorldCitySubagentOutput(
                russian_name="Киров",
                region_ru="Кировская область, Россия",
                brief_summary="Город на реке Вятке с хвойными лесами и холмистым рельефом.",
                details_title="Подробнее о Кирове",
                details_paragraphs=("Киров расположен на высоком берегу Вятки.",),
                source_label="",
                source_url="",
            )
        if spec.name == "immich_memory":
            return ImmichMemorySubagentOutput(
                day_narrative_brief="Тёплый летний день у воды и прогулка по набережной.",
                notable_details=("мягкий вечерний свет",),
                photo_captions=("Прогулка по набережной",),
            )
        if spec.name == "earth_science":
            if spec.tools:
                await spec.tools[0].handler({"query": "permafrost"})
            return EarthScienceSubagentOutput(
                paper_doi="10.1038/s41561-026-00001-x",
                title_ru="Ускорение таяния арктической мерзлоты",
                journal="Nature Geoscience",
                publication_date="2026-11-12",
                brief_summary="Спутниковая интерферометрия по 120 бассейнам показала ускорение на 14%.",
                details_title="Методы и выводы исследования мерзлоты",
                methods_paragraph="Спутниковая интерферометрия InSAR по 120 арктическим бассейнам.",
                results_paragraph="Скорость просадки грунта выросла на 14% за последнее десятилетие.",
                conclusions_paragraph="Локальный гидрологический дренаж усиливает деградацию мерзлоты.",
            )
        return HistorySubagentOutput(
            year=1895,
            event_key="1895_polar_expedition",
            event_title_ru="Экспедиция к северным широтам",
            brief_summary="Историческая экспедиция зафиксировала новые данные о течениях.",
            details_title="Подробнее об экспедиции 1895 года",
            details_paragraphs=("Маршрут пролегал через Баренцево море.",),
            source_label="",
            source_url="",
        )

    runner = MagicMock(spec=SubagentRunner)
    runner.run = AsyncMock(side_effect=_fake_run)
    return runner


def _make_ctx(
    *,
    target_date: date,
    recent_blobs: list[str] | None = None,
) -> PipelineContext:
    return PipelineContext(
        slot_id="morning",
        slot_label="Утренний",
        reference_local_dt=datetime(target_date.year, target_date.month, target_date.day, 9, 0),
        bus=ArtifactBus(),
        subagent=_make_stub_subagent(),
        history=parse_digest_history(recent_blobs or []),
        session_factory=MagicMock(),
    )

def test_climate_zone_v2_separates_polar_cold_from_nordic_and_injects_antarctica(
    tmp_path: Path,
) -> None:
    """Verifies Siberia/Alaska/AQ land in POLAR_COLD while Norway lands in NORDIC_MARITIME."""
    oymyakon = WorldCity(1, "Oymyakon", "RU", 63.46, 142.78, 500, 741)
    fairbanks = WorldCity(2, "Fairbanks", "US", 64.84, -147.72, 32000, 136)
    tromso = WorldCity(3, "Tromso", "NO", 69.65, 18.96, 77000, 10)
    vostok = WorldCity(4, "Vostok Station", "AQ", -78.46, 106.84, 15, 3488)

    assert classify_climate_zone(oymyakon) is ClimateZone.POLAR_COLD
    assert classify_climate_zone(fairbanks) is ClimateZone.POLAR_COLD
    assert classify_climate_zone(vostok) is ClimateZone.POLAR_COLD
    assert classify_climate_zone(tromso) is ClimateZone.NORDIC_MARITIME

    tsv_gz = tmp_path / "cities.tsv.gz"
    with gzip.open(tsv_gz, "wt", encoding="utf-8") as fh:
        fh.write("1\tOymyakon\tRU\t63.46\t142.78\t500\t741\n")
        fh.write("3\tTromso\tNO\t69.65\t18.96\t77000\t10\n")

    catalog = load_world_city_catalog(tsv_gz, include_polar_stations=True)
    assert catalog.country_count == 3
    assert catalog.total_cities > 2


@pytest.mark.asyncio
async def test_climate_anomaly_client_computes_normal_and_caches_per_instance() -> None:
    """Computes mean over +-3 calendar day window across years and caches repeated calls."""
    call_counter: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        call_counter.append(1)
        dates: list[str] = []
        temps: list[float] = []
        for year in range(2010, 2021):
            dates.extend([f"{year}-12-17", f"{year}-12-18", f"{year}-12-19", f"{year}-07-15"])
            temps.extend([-6.0, -5.0, -4.0, 22.0])
        return httpx.Response(200, json={"daily": {"time": dates, "temperature_2m_mean": temps}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ClimateAnomalyClient(http_client=http_client)
        snap = await client.get_temperature_anomaly(
            lat=55.7029,
            lon=37.5308,
            target_date=date(2026, 12, 18),
            current_temp_c=1.0,
        )
        assert snap is not None
        assert snap.normal_temp_c == pytest.approx(-5.0)
        assert snap.delta_c == pytest.approx(6.0)
        assert snap.period_label == "1991–2020"
        assert len(call_counter) == 1

        # Different calendar day at the same coordinates MUST hit the full-year cache (0 extra HTTP calls)
        snap_next = await client.get_temperature_anomaly(
            lat=55.7029,
            lon=37.5308,
            target_date=date(2026, 12, 19),
            current_temp_c=1.0,
        )
        assert snap_next is not None
        assert len(call_counter) == 1

        # Second call for same location/day hits per-instance cache (zero HTTP calls).
        snap_cached = await client.get_temperature_anomaly(
            lat=55.7029,
            lon=37.5308,
            target_date=date(2026, 12, 18),
            current_temp_c=-2.0,
        )
        assert snap_cached is not None
        assert snap_cached.delta_c == pytest.approx(3.0)
        assert len(call_counter) == 1


@pytest.mark.asyncio
async def test_registry_selects_2_to_3_modifiers_with_antirepeat_and_runs_dag() -> None:
    """Selects 2-3 modifiers with anti-repeat and runs them through ArtifactBus DAG."""
    catalog = WorldCityCatalog(
        {
            "AQ": (WorldCity(9000001, "Vostok Station", "AQ", -78.46, 106.84, 15, 3488),),
        }
    )
    registry = ModifierRegistry(
        [
            WorldCityModifier(world_cities=catalog),
            EarthNewsModifier(openalex_client=_make_mock_openalex()),
            ThisDayInHistoryModifier(),
        ]
    )
    prev_blob = json.dumps({"modifiers": ["world_city", "earth_news"], "tags": {}})
    history = parse_digest_history([prev_blob])
    assert history.recent_modifier_sets == (frozenset({"world_city", "earth_news"}),)

    picked = registry.select_for_slot(
        required=(),
        random_pool=("world_city", "earth_news", "this_day_in_history"),
        random_min=2,
        random_max=3,
        recent_sets=history.recent_modifier_sets,
    )
    assert 2 <= len(picked) <= 3
    assert frozenset(picked) != history.recent_modifier_sets[0]

    ctx = _make_ctx(target_date=date(2026, 12, 18), recent_blobs=[prev_blob])
    report = await run_modifier_dag(registry.resolve(picked), ctx)
    assert len(report.succeeded_ids) == len(picked)
    assert len(ctx.bus.get(COMPOSER_BRIEFS)) == len(picked)


@pytest.mark.asyncio
async def test_immich_client_paginates_filters_deduplicates_and_downloads_preview() -> None:
    """Paginates POST /api/search/metadata, parses shot_at, filters Null Island, downloads preview."""
    seen_headers: list[str] = []
    seen_pages: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("x-api-key", ""))
        if request.url.path == "/api/search/metadata":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["albumIds"] == ["alb-1"]
            assert payload["type"] == "IMAGE"
            assert payload["withExif"] is True
            page = int(payload["page"])
            seen_pages.append(page)
            if page == 1:
                return httpx.Response(
                    200,
                    json={
                        "assets": {
                            "nextPage": "2",
                            "items": [
                                {"id": "vid-1", "type": "VIDEO"},
                                {
                                    "id": "img-bad-gps",
                                    "type": "IMAGE",
                                    "exifInfo": {
                                        "dateTimeOriginal": "2024-01-10",
                                        "latitude": 0.0,
                                        "longitude": 0.0,
                                    },
                                },
                                {
                                    "id": "img-1",
                                    "type": "IMAGE",
                                    "localDateTime": "2024-07-14T15:30:00Z",
                                    "exifInfo": {
                                        "dateTimeOriginal": "2024-07-14T15:30:00+03:00",
                                        "latitude": 55.7298,
                                        "longitude": 37.6019,
                                        "city": "Москва",
                                        "country": "Россия",
                                        "description": "Прогулка по набережной",
                                    },
                                },
                            ],
                        }
                    },
                )
            if page == 2:
                return httpx.Response(
                    200,
                    json={
                        "assets": {
                            "nextPage": None,
                            "items": [
                                {
                                    "id": "img-1",
                                    "type": "IMAGE",
                                    "exifInfo": {"city": "Duplicate"},
                                },
                                {
                                    "id": "img-2",
                                    "type": "IMAGE",
                                    "exifInfo": {
                                        "dateTimeOriginal": "2023-05-09T12:00:00+03:00",
                                        "latitude": 59.9343,
                                        "longitude": 30.3351,
                                        "city": "Санкт-Петербург",
                                        "country": "Россия",
                                        "description": "",
                                    },
                                },
                            ],
                        }
                    },
                )
        if request.url.path == "/api/assets/img-1/original":
            jxl_buf = io.BytesIO()
            Image.new("RGB", (64, 48), color=(40, 120, 200)).save(jxl_buf, format="JXL")
            return httpx.Response(200, content=jxl_buf.getvalue())
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = ImmichClient(
            http_client=http_client,
            base_url="http://192.168.40.192:2283",
            api_key=SecretStr("secret-immich-key"),
        )
        images = await client.list_album_images("alb-1")
        assert seen_pages == [1, 2]
        assert [img.asset_id for img in images] == ["img-bad-gps", "img-1", "img-2"]
        assert images[0].lat is None
        assert images[0].lon is None
        assert images[0].shot_date == date(2024, 1, 10)
        assert images[0].shot_at is None
        assert images[1].shot_date == date(2024, 7, 14)
        assert images[1].shot_at is not None
        assert images[1].shot_at.strftime("%H:%M") == "15:30"
        assert images[1].lat == 55.7298
        assert images[1].lon == 37.6019
        assert images[1].exif_city == "Москва"
        assert images[1].description == "Прогулка по набережной"
        assert images[2].exif_city == "Санкт-Петербург"

        photo_jpeg = await client.download_photo("img-1")
        assert photo_jpeg.startswith(b"\xff\xd8\xff")
        with Image.open(io.BytesIO(photo_jpeg)) as decoded:
            assert decoded.format == "JPEG"
            assert decoded.size == (64, 48)
        assert seen_headers == ["secret-immich-key", "secret-immich-key", "secret-immich-key"]


@pytest.mark.asyncio
async def test_immich_client_guards_next_page_cycle_and_fails_fast_on_bad_schema() -> None:
    """Stops cleanly on looping nextPage tokens and raises ImmichClientError on invalid schema."""
    call_counter: list[int] = []

    def looping_handler(request: httpx.Request) -> httpx.Response:
        call_counter.append(1)
        assert request.url.path == "/api/search/metadata"
        return httpx.Response(
            200,
            json={
                "assets": {
                    "nextPage": "1",
                    "items": [{"id": "img-loop", "type": "IMAGE", "exifInfo": {}}],
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(looping_handler)) as http_client:
        client = ImmichClient(
            http_client=http_client,
            base_url="http://192.168.40.192:2283",
            api_key=SecretStr("secret-immich-key"),
        )
        images = await client.list_album_images("alb-loop")
        assert len(call_counter) == 1
        assert [img.asset_id for img in images] == ["img-loop"]

    def bad_schema_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(200, json={"unexpected": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_schema_handler)) as http_client:
        client = ImmichClient(
            http_client=http_client,
            base_url="http://192.168.40.192:2283",
            api_key=SecretStr("secret-immich-key"),
        )
        with pytest.raises(ImmichClientError, match="missing 'assets' object"):
            await client.list_album_images("alb-bad")

    def bad_next_page_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={"assets": {"nextPage": "not-a-number", "items": []}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_next_page_handler)) as http_client:
        client = ImmichClient(
            http_client=http_client,
            base_url="http://192.168.40.192:2283",
            api_key=SecretStr("secret-immich-key"),
        )
        with pytest.raises(ImmichClientError, match=r"non-numeric 'assets\.nextPage'"):
            await client.list_album_images("alb-bad-page")


def test_make_user_message_encodes_multimodal_images_and_rejects_invalid_bytes() -> None:
    """Encodes JPEG/PNG/WebP into OpenAI image_url data URIs and fails fast on unknown bytes."""
    plain = make_user_message("hello")
    assert plain == {"role": "user", "content": "hello"}

    jpeg_msg = make_user_message("look", images=(b"\xff\xd8\xffPHOTO",))
    assert jpeg_msg["role"] == "user"
    content = jpeg_msg["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,/9j/UEhPVE8="},
    }

    assert detect_image_mime(b"\x89PNG\r\n\x1a\nDATA") == "image/png"
    assert detect_image_mime(b"RIFF1234WEBPDATA") == "image/webp"

    with pytest.raises(LlmClientError, match="empty"):
        make_user_message("bad", images=(b"",))
    with pytest.raises(LlmClientError, match="Unsupported image"):
        make_user_message("bad", images=(b"<html>not an image</html>",))


@pytest.mark.asyncio
async def test_climate_client_fetch_day_weather_and_skips_future() -> None:
    """Fetches historical daily weather for past dates and skips today/future."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("start_date") == "2024-07-14"
        return httpx.Response(
            200,
            json={
                "daily": {
                    "temperature_2m_mean": [21.4],
                    "temperature_2m_max": [26.2],
                    "temperature_2m_min": [15.8],
                    "precipitation_sum": [1.5],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = ClimateAnomalyClient(http_client=http_client)
        future_res = await client.fetch_day_weather(
            lat=55.7,
            lon=37.6,
            target_date=date(2026, 12, 18),
            today=date(2026, 12, 18),
        )
        assert future_res is None

        past_res = await client.fetch_day_weather(
            lat=55.7,
            lon=37.6,
            target_date=date(2024, 7, 14),
            today=date(2026, 12, 18),
        )
        assert past_res is not None
        assert past_res.temp_mean_c == 21.4
        summary = past_res.to_russian_summary()
        assert "+21.4°C" in summary
        assert "1.5 мм" in summary


@pytest.mark.asyncio
async def test_immich_memory_modifier_enriches_emits_rich_photo_and_avoids_repeat() -> None:
    """Selects unseen Immich photo, enriches via Nominatim + Open-Meteo, and publishes RichSection."""
    mock_immich = MagicMock(spec=ImmichClient)
    mock_immich.list_album_images = AsyncMock(
        return_value=(
            ImmichAsset(
                asset_id="asset-old",
                shot_date=date(2023, 5, 1),
                shot_at=datetime(2023, 5, 1, 14, 0),
                lat=55.7,
                lon=37.5,
                exif_city="Москва",
                exif_country="Россия",
                description="",
            ),
            ImmichAsset(
                asset_id="asset-fresh",
                shot_date=date(2024, 7, 14),
                shot_at=datetime(2024, 7, 14, 19, 15),
                lat=55.7298,
                lon=37.6019,
                exif_city="Москва",
                exif_country="Россия",
                description="Летний вечер",
            ),
        )
    )
    mock_immich.download_photo = AsyncMock(return_value=b"\xff\xd8\xffJPEGDATA")
    mock_geo = MagicMock(spec=ReverseGeocoderClient)
    mock_geo.reverse_levels = AsyncMock(
        return_value=[
            PlaceLevel(kind="spot", label="Парк Горького & Набережная"),
            PlaceLevel(kind="district", label="Якиманка"),
        ]
    )
    mock_climate = MagicMock(spec=ClimateAnomalyClient)
    mock_climate.fetch_day_weather = AsyncMock(
        return_value=HistoricalDayWeather(
            target_date=date(2024, 7, 14),
            temp_mean_c=21.4,
            temp_max_c=26.0,
            temp_min_c=16.0,
            precipitation_mm=0.0,
        )
    )

    recent_blobs = ['{"modifiers": ["immich_memory"], "history_tags": [{"modifier_id": "immich_memory", "key": "immich_asset_id", "value": "asset-old"}]}']
    history = parse_digest_history(recent_blobs)
    assert history.values_for("immich_asset_id") == frozenset({"asset-old"})

    modifier = ImmichMemoryModifier(
        immich_client=mock_immich,
        album_id="alb-1",
        reverse_geocoder=mock_geo,
        climate_client=mock_climate,
        geocode_delay_sec=0.0,
    )
    ctx = _make_ctx(target_date=date(2026, 12, 18), recent_blobs=recent_blobs)
    await modifier.run(ctx)

    media = ctx.bus.get(MEDIA_ASSETS)
    assert len(media) == 1
    assert media[0].asset_id == "asset-fresh"
    assert media[0].image_bytes == b"\xff\xd8\xffJPEGDATA"
    assert "14.07.2024" in media[0].caption
    assert "Парк Горького & Набережная" in media[0].caption

    sections = ctx.bus.get(RICH_SECTIONS)
    assert len(sections) == 1
    assert sections[0].section_id == "immich_memory"

    tags = ctx.bus.get(HISTORY_TAGS)
    assert any(tag.key == "immich_asset_id" and tag.value == "asset-fresh" for tag in tags)

    briefs = ctx.bus.get(COMPOSER_BRIEFS)
    assert len(briefs) == 1
    assert "14 июля 2024" in briefs[0].body
    assert "19:15" in media[0].caption
    assert "Парк Горького & Набережная, Якиманка" in briefs[0].body
    assert "+21.4°C" in briefs[0].body
    assert "55.7298" not in briefs[0].body


def test_cluster_day_stay_points_merges_within_500m_and_caps_at_4_preserving_chosen() -> None:
    """Clusters nearby consecutive GPS photos (~500m) and caps stops at 4 while keeping chosen."""
    day = date(2026, 8, 17)
    chosen = ImmichAsset(
        asset_id="stop-5-chosen",
        shot_date=day,
        shot_at=datetime(2026, 8, 17, 19, 30),
        lat=55.7500,
        lon=37.6500,
        exif_city="Москва",
        exif_country="Россия",
        description="",
    )
    assets = (
        # Stop 1: 2 photos ~100m apart
        ImmichAsset("s1-a", day, datetime(2026, 8, 17, 10, 0), 55.7000, 37.5000, "", "", ""),
        ImmichAsset("s1-b", day, datetime(2026, 8, 17, 10, 20), 55.7008, 37.5005, "", "", ""),
        # Stop 2: 3 photos
        ImmichAsset("s2-a", day, datetime(2026, 8, 17, 12, 0), 55.7200, 37.5500, "", "", ""),
        ImmichAsset("s2-b", day, datetime(2026, 8, 17, 12, 10), 55.7205, 37.5502, "", "", ""),
        ImmichAsset("s2-c", day, datetime(2026, 8, 17, 12, 30), 55.7202, 37.5508, "", "", ""),
        # Stop 3: 1 photo (lowest count, should be dropped by 4-stop cap)
        ImmichAsset("s3-a", day, datetime(2026, 8, 17, 14, 0), 55.7350, 37.5900, "", "", ""),
        # Stop 4: 2 photos
        ImmichAsset("s4-a", day, datetime(2026, 8, 17, 16, 0), 55.7420, 37.6200, "", "", ""),
        ImmichAsset("s4-b", day, datetime(2026, 8, 17, 16, 40), 55.7422, 37.6203, "", "", ""),
        # Stop 5: chosen (1 photo, MUST be preserved)
        chosen,
        # Different day photo (must be ignored)
        ImmichAsset("other-day", date(2026, 8, 18), datetime(2026, 8, 18, 11, 0), 55.76, 37.66, "", "", ""),
    )

    stops = cluster_day_stay_points(assets, chosen=chosen)
    assert len(stops) == 4
    assert [s.photo_count for s in stops] == [2, 3, 2, 1]
    assert stops[-1].contains_chosen is True
    assert stops[0].start_time == datetime(2026, 8, 17, 10, 0)
    assert stops[0].end_time == datetime(2026, 8, 17, 10, 20)


@pytest.mark.asyncio
async def test_immich_day_route_reuses_anchor_geocode_and_handles_no_gps_chosen_photo() -> None:
    """Falls back to day's primary GPS stop when chosen photo lacks GPS and reuses anchor geocode."""
    day = date(2026, 7, 10)
    chosen_no_gps = ImmichAsset(
        asset_id="chosen-no-gps",
        shot_date=day,
        shot_at=datetime(2026, 7, 10, 15, 0),
        lat=None,
        lon=None,
        exif_city="",
        exif_country="",
        description="",
    )
    tula_p1 = ImmichAsset("t1", day, datetime(2026, 7, 10, 11, 0), 54.1931, 37.6173, "Тула", "Россия", "")
    tula_p2 = ImmichAsset("t2", day, datetime(2026, 7, 10, 12, 30), 54.1935, 37.6178, "Тула", "Россия", "")
    park_p3 = ImmichAsset("t3", day, datetime(2026, 7, 10, 17, 15), 54.2100, 37.6400, "Тула", "Россия", "")

    mock_immich = MagicMock(spec=ImmichClient)
    mock_immich.list_album_images = AsyncMock(return_value=(chosen_no_gps, tula_p1, tula_p2, park_p3))
    mock_immich.download_photo = AsyncMock(return_value=b"\xff\xd8\xffJPEGDATA")

    async def fake_reverse(*, lat: float, lon: float, lang: str = "ru") -> list[PlaceLevel]:
        _ = (lon, lang)
        if lat < 54.20:
            return [PlaceLevel("spot", "Тульский кремль"), PlaceLevel("city", "Тула")]
        return [PlaceLevel("spot", "Центральный парк"), PlaceLevel("city", "Тула")]

    mock_geo = MagicMock(spec=ReverseGeocoderClient)
    mock_geo.reverse_levels = AsyncMock(side_effect=fake_reverse)
    mock_climate = MagicMock(spec=ClimateAnomalyClient)
    mock_climate.fetch_day_weather = AsyncMock(
        return_value=HistoricalDayWeather(
            target_date=day,
            temp_mean_c=23.5,
            temp_max_c=27.0,
            temp_min_c=18.0,
            precipitation_mm=0.0,
        )
    )

    recent_blobs = [
        '{"history_tags": [{"modifier_id": "immich_memory", "key": "immich_asset_id", "value": "t1"}, {"modifier_id": "immich_memory", "key": "immich_asset_id", "value": "t2"}, {"modifier_id": "immich_memory", "key": "immich_asset_id", "value": "t3"}]}',
    ]
    modifier = ImmichMemoryModifier(
        immich_client=mock_immich,
        album_id="alb-1",
        reverse_geocoder=mock_geo,
        climate_client=mock_climate,
        geocode_delay_sec=0.0,
    )
    ctx = _make_ctx(target_date=date(2026, 12, 20), recent_blobs=recent_blobs)
    await modifier.run(ctx)

    media = ctx.bus.get(MEDIA_ASSETS)
    assert len(media) == 1
    assert media[0].asset_id == "chosen-no-gps"
    assert mock_geo.reverse_levels.await_count == 2
    targets = ctx.bus.get(GEO_TARGETS)
    assert len(targets) == 1
    assert targets[0].label == "Тульский кремль, Тула"
    mock_climate.fetch_day_weather.assert_awaited_once()

    brief = ctx.bus.get(COMPOSER_BRIEFS)[0]
    assert "маршрут этого дня по альбому (4 фото)" in brief.body
    assert "11:00–12:30: Тульский кремль, Тула (2 фото)" in brief.body
    assert "17:15: Центральный парк, Тула (1 фото)" in brief.body
    assert "54.19" not in brief.body


@pytest.mark.asyncio
async def test_world_city_modifier_passes_low_elevation_and_emits_map_section() -> None:
    """Verifies elevation is passed verbatim and an interactive InputRichBlockMap is published."""
    city = WorldCity(
        geoname_id=548408,
        name="Kirov",
        country_code="RU",
        lat=58.60,
        lon=49.66,
        population=470000,
        elevation_m=150,
    )
    catalog = WorldCityCatalog({"RU": (city,)})
    modifier = WorldCityModifier(world_cities=catalog)
    ctx = _make_ctx(target_date=date(2026, 12, 19))
    await modifier.run(ctx)

    briefs = ctx.bus.get(COMPOSER_BRIEFS)
    assert len(briefs) == 1
    assert "высота 150 м" in briefs[0].body
    sections = ctx.bus.get(RICH_SECTIONS)
    assert len(sections) == 1
    assert sections[0].section_id == "world_city"
    assert len(sections[0].blocks) == 2
    targets = ctx.bus.get(GEO_TARGETS)
    assert len(targets) == 1
    assert targets[0].label == "Киров"


@pytest.mark.asyncio
async def test_climate_anomaly_client_retries_once_on_read_timeout() -> None:
    """Retries once on transient ReadTimeout and returns valid 30-year normal."""
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            msg = "simulated read timeout"
            raise httpx.ReadTimeout(msg, request=request)
        dates = [f"{year}-12-20" for year in range(1991, 2021)]
        temps = [-6.0 for _ in dates]
        return httpx.Response(200, json={"daily": {"time": dates, "temperature_2m_mean": temps}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = ClimateAnomalyClient(http_client=http_client, timeout_sec=5.0)
        snap = await client.get_temperature_anomaly(
            lat=55.7029,
            lon=37.5308,
            target_date=date(2026, 12, 20),
            current_temp_c=0.0,
        )
        assert snap is not None
        assert snap.normal_temp_c == pytest.approx(-6.0)
        assert snap.delta_c == pytest.approx(6.0)
        assert len(attempts) == 2


def test_unified_weather_context_separates_current_saved_and_modifier_roles() -> None:
    """Separates current location, watched cities, and modifier places into distinct prompt sections."""
    current = UnifiedCityTelemetry(
        target=GeoTarget("МГУ", 55.7, 37.5, None, role="current", source_modifier="saved_places"),
        weather_line="МГУ: завтра +1°C",
        lat=55.7,
        lon=37.5,
        aqi_label=None,
        daylight_delta_min=2,
        climate_anomaly=None,
        report=WeatherReport(
            label="МГУ",
            role="current",
            temp_c=None,
            temp_min_c=-1,
            temp_max_c=1,
            feels_like_c=-2,
            description="снег",
            climate_mean_c=None,
            anomaly_c=None,
            is_forecast=True,
        ),
    )
    kirov = UnifiedCityTelemetry(
        target=GeoTarget("Киров", 58.6, 49.6, None, role="saved", source_modifier="saved_places"),
        weather_line="Киров: завтра -21°C",
        lat=58.6,
        lon=49.6,
        aqi_label=None,
        daylight_delta_min=None,
        climate_anomaly=None,
        report=WeatherReport(
            label="Киров",
            role="saved",
            temp_c=None,
            temp_min_c=-24,
            temp_max_c=-21,
            feels_like_c=-27,
            description="мороз",
            climate_mean_c=None,
            anomaly_c=None,
            is_forecast=True,
        ),
    )
    suzdal = UnifiedCityTelemetry(
        target=GeoTarget(
            "Суздаль",
            56.4,
            40.4,
            None,
            role="immich_memory",
            source_modifier="immich_memory",
            placement_hint="для блока «Фотовоспоминание»",
        ),
        weather_line="Суздаль: завтра 0°C",
        lat=56.4,
        lon=40.4,
        aqi_label=None,
        daylight_delta_min=None,
        climate_anomaly=None,
        report=WeatherReport(
            label="Суздаль",
            role="immich_memory",
            temp_c=None,
            temp_min_c=-2,
            temp_max_c=0,
            feels_like_c=-3,
            description="пасмурно",
            climate_mean_c=None,
            anomaly_c=None,
            is_forecast=True,
        ),
    )
    ctx = UnifiedWeatherContext(
        current_city=current,
        other_cities=(kirov, suzdal),
        kp_index=None,
        forecast_tomorrow=True,
        target_date=date(2026, 12, 21),
    )
    rendered = "\n".join(ctx.format_prompt_lines())
    assert "она физически здесь" in rendered
    assert "адресата сейчас там НЕТ" in rendered
    assert "Погода в местах из модификаторов" in rendered
    assert "для блока «Фотовоспоминание»" in rendered
    assert "+2 мин к предыдущему дню" in rendered
