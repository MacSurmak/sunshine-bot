"""Offline combat-grade tests for algorithmic digest modifiers and Phase 1 pre-fetch clients.

Responsibility:
    Verifies:
    1. 7-zone `classify_climate_zone` separating `POLAR_COLD` (Siberia/Alaska/Antarctica)
       from `NORDIC_MARITIME` (Gulf Stream coasts) and `include_polar_stations=True`.
    2. `ClimateAnomalyClient` 30-year Open-Meteo normal math, calendar year-wrap window,
       and per-instance memoization.
    3. `EarthNewsClient` RSS 2.0 / Atom XML parsing, HTML stripping, and title anti-repeat.
    4. `ModifierOrchestrator` 2-3 modifier selection, DB-backed anti-repeat via
       `weather_json`, concurrent pre-fetching, and fail-safe degradation.

Invariants:
    - 100% offline: uses `httpx.MockTransport` and mock clients with zero network access.

Dependencies:
    gzip, json, datetime, pathlib, unittest.mock, httpx, pytest, bot_core.*.

Extension Point:
    Add Phase 2 `immich_memory` and `science_map` modifier tests here.
"""

from __future__ import annotations

import gzip
import io
import json
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from PIL import Image
from pydantic import SecretStr

from bot_core.application.modifier_orchestrator import (
    ModifierKind,
    ModifierOrchestrator,
    extract_recent_immich_ids,
    extract_recent_modifier_sets,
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
    ClimateAnomalySnapshot,
    EarthNewsClient,
    EarthNewsItem,
    HistoricalDayWeather,
    OnThisDayClient,
    OnThisDayEvent,
    WikiSummaryClient,
    parse_earth_news_feed,
)
from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient, WeatherSnapshot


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


def test_parse_earth_news_feed_handles_rss_atom_and_invalid_xml() -> None:
    """Parses both RSS 2.0 and Atom feeds, stripping HTML tags cleanly."""
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Sentinel-2C &amp; Arctic Sea Ice</title>
        <description>&lt;p&gt;New &lt;b&gt;optical&lt;/b&gt; imagery from Svalbard.&lt;/p&gt;</description>
        <link>https://example.org/rss1</link>
      </item>
    </channel></rss>"""
    rss_items = parse_earth_news_feed(rss_xml, source="ESA")
    assert len(rss_items) == 1
    assert rss_items[0].title == "Sentinel-2C & Arctic Sea Ice"
    assert rss_items[0].summary == "New optical imagery from Svalbard."

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>Antarctic Ozone Recovery</title>
        <summary>Measured over Halley Bay.</summary>
        <link href="https://example.org/atom1" />
      </entry>
    </feed>"""
    atom_items = parse_earth_news_feed(atom_xml, source="NASA")
    assert len(atom_items) == 1
    assert atom_items[0].title == "Antarctic Ozone Recovery"
    assert atom_items[0].link == "https://example.org/atom1"

    assert parse_earth_news_feed("<broken><xml", source="Bad") == []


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
        assert "теплее" in snap.to_fact_line("Воробьёвы горы")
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
async def test_modifier_orchestrator_prefetches_2_to_3_modifiers_with_antirepeat() -> None:
    """Pre-fetches 2-3 modifiers concurrently, formats prompt lines, and parses history."""
    catalog = WorldCityCatalog(
        {
            "AQ": (WorldCity(9000001, "Vostok Station", "AQ", -78.46, 106.84, 15, 3488),),
        }
    )
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(
        return_value=WeatherSnapshot(
            label="Vostok Station",
            city_name="Vostok Station",
            temp_c=-38,
            feels_like_c=-46,
            description="ясно",
            wind_speed_ms=5,
            wind_advice_key="breezy",
            humidity_pct=60,
            pressure_hpa=625,
            sunrise_utc=None,
            sunset_utc=None,
            daylight_hm="24 ч 00 мин",
            lat=-78.46,
            lon=106.84,
        )
    )
    mock_climate = MagicMock(spec=ClimateAnomalyClient)
    mock_climate.get_temperature_anomaly = AsyncMock(
        return_value=ClimateAnomalySnapshot(
            normal_temp_c=-5.0,
            current_temp_c=1.0,
            delta_c=6.0,
            sample_days=210,
            period_label="1991–2020",
        )
    )
    mock_news = MagicMock(spec=EarthNewsClient)
    mock_news.pick_recent_item = AsyncMock(
        return_value=EarthNewsItem(
            source="NASA Earth Observatory",
            title="Glacier Retreat Mapped in High Resolution",
            summary="New interferometric radar data.",
            link="https://earthobservatory.nasa.gov/example",
        )
    )

    orchestrator = ModifierOrchestrator(
        weather_client=mock_weather,
        world_cities=catalog,
        climate_client=mock_climate,
        earth_news_client=mock_news,
    )
    current_snap = WeatherSnapshot(
        label="Воробьёвы горы",
        city_name="Москва",
        temp_c=1,
        feels_like_c=-2,
        description="небольшой снег",
        wind_speed_ms=3,
        wind_advice_key="calm",
        humidity_pct=82,
        pressure_hpa=1012,
        sunrise_utc=None,
        sunset_utc=None,
        daylight_hm="7 ч 01 мин",
        lat=55.7029,
        lon=37.5308,
    )

    prev_blob = json.dumps({"snapshots": [], "modifiers": ["world_city", "climate_anomaly"]})
    parsed_history = extract_recent_modifier_sets([prev_blob])
    assert parsed_history == [frozenset({ModifierKind.WORLD_CITY, ModifierKind.CLIMATE_ANOMALY})]

    bundle = await orchestrator.prefetch_bundle(
        current_snap=current_snap,
        target_date=date(2026, 12, 18),
        recent_weather_json=[prev_blob],
    )
    assert 2 <= len(bundle.selected_kinds) <= 3
    assert len(bundle.payloads) == len(bundle.selected_kinds)
    assert frozenset(bundle.selected_kinds) != parsed_history[0]
    prompt_lines = "\n".join(bundle.to_prompt_lines())
    assert "Предзагруженные тематические модификаторы" in prompt_lines


@pytest.mark.asyncio
async def test_wiki_summary_client_extracts_summary_and_skips_disambiguation() -> None:
    """Returns clean geographic summary for real articles and None for disambiguation/404."""
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/Yellowknife"):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "extract": "Yellowknife is the capital and largest city of the Northwest Territories in Canada, located on the northern shore of Great Slave Lake.",
                },
            )
        if path.endswith("/Mercury"):
            return httpx.Response(200, json={"type": "disambiguation", "extract": "May refer to..."})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = WikiSummaryClient(http_client=http_client)
        summary = await client.get_summary("Yellowknife")
        assert summary is not None
        assert "Great Slave Lake" in summary
        assert await client.get_summary("Mercury") is None
        assert await client.get_summary("NoSuchPlaceXYZ") is None


@pytest.mark.asyncio
async def test_wiki_summary_client_prefers_ru_and_falls_back_to_en() -> None:
    """Queries ru.wikipedia.org first and falls back to en.wikipedia.org on 404."""
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "ru.wikipedia.org" and request.url.path.endswith("/Ushuaia"):
            return httpx.Response(
                200,
                json={"type": "standard", "extract": "Ушуая — самый южный город на Земле."},
            )
        if request.url.host == "en.wikipedia.org" and request.url.path.endswith("/Plumtree"):
            return httpx.Response(
                200,
                json={"type": "standard", "extract": "Plumtree is a border town in Zimbabwe."},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = WikiSummaryClient(http_client=http_client)
        ru_res = await client.get_summary("Ushuaia")
        assert ru_res is not None
        assert "Ушуая" in ru_res
        assert seen_hosts == ["ru.wikipedia.org"]

        seen_hosts.clear()
        en_res = await client.get_summary("Plumtree")
        assert en_res is not None
        assert "Zimbabwe" in en_res
        assert seen_hosts == ["ru.wikipedia.org", "en.wikipedia.org"]


@pytest.mark.asyncio
async def test_on_this_day_client_samples_verified_events_and_caches() -> None:
    """Samples verified Wikipedia events without string heuristics and caches per day."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        calls.append(1)
        return httpx.Response(
            200,
            json={
                "events": [
                    {"year": 1820, "text": "Русская экспедиция открыла побережье Антарктиды."},
                    {"year": 1995, "text": "Открыт небольшой городской парк."},
                    {"year": 0, "text": "Invalid year skipped."},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OnThisDayClient(http_client=http_client)
        batch = await client.sample_events(date(2026, 12, 18), count=1)
        assert len(batch) == 1
        assert batch[0].year in {1820, 1995}
        assert len(calls) == 1

        # Second call for same day hits cache and respects exclude_keys.
        batch2 = await client.sample_events(
            date(2026, 12, 18),
            count=2,
            exclude_keys=frozenset({batch[0].dedup_key}),
        )
        assert len(batch2) == 1
        assert batch2[0].dedup_key != batch[0].dedup_key
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_modifier_orchestrator_enriches_world_city_with_wiki_and_history() -> None:
    """Enriches world_city with exact Wikipedia summary and runs THIS_DAY_IN_HISTORY."""
    catalog = WorldCityCatalog(
        {"NO": (WorldCity(1, "Tromso", "NO", 69.65, 18.96, 77000, 10),)}
    )
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_weather.get_by_coords = AsyncMock(
        return_value=WeatherSnapshot(
            label="Tromso",
            city_name="Tromso",
            temp_c=-2,
            feels_like_c=-6,
            description="снег",
            wind_speed_ms=4,
            wind_advice_key="calm",
            humidity_pct=80,
            pressure_hpa=1008,
            sunrise_utc=None,
            sunset_utc=None,
            daylight_hm="0 ч 00 мин",
            lat=69.65,
            lon=18.96,
        )
    )
    mock_wiki = MagicMock(spec=WikiSummaryClient)
    mock_wiki.get_summary = AsyncMock(return_value="Тромсё — город за Полярным кругом в Норвегии.")
    mock_otd = MagicMock(spec=OnThisDayClient)
    mock_otd.sample_events = AsyncMock(
        return_value=(
            OnThisDayEvent(
                year=1957,
                text="Запущена первая полярная метеостанция.",
            ),
        )
    )

    orchestrator = ModifierOrchestrator(
        weather_client=mock_weather,
        world_cities=catalog,
        wiki_client=mock_wiki,
        on_this_day_client=mock_otd,
        min_modifiers=2,
        max_modifiers=2,
    )
    bundle = await orchestrator.prefetch_bundle(
        current_snap=None,
        target_date=date(2026, 12, 18),
        recent_weather_json=[],
    )
    assert set(bundle.active_kind_values) == {"world_city", "this_day_in_history"}
    joined = "\n".join(bundle.to_prompt_lines())
    assert "Тромсё — город за Полярным кругом" in joined
    assert "1957 год" in joined
    progress_desc = bundle.describe_for_progress()
    assert "Tromso" in progress_desc
    assert "день в истории" in progress_desc


@pytest.mark.asyncio
async def test_immich_client_paginates_filters_deduplicates_and_downloads_preview() -> None:
    """Paginates POST /api/search/metadata, skips VIDEO/dupes, filters Null Island, downloads preview."""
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
                                    "exifInfo": {"latitude": 0.0, "longitude": 0.0},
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
        assert images[1].shot_date == date(2024, 7, 14)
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

    jpeg_msg = make_user_message("look", image_bytes=b"\xff\xd8\xffPHOTO")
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
        make_user_message("bad", image_bytes=b"")
    with pytest.raises(LlmClientError, match="Unsupported image"):
        make_user_message("bad", image_bytes=b"<html>not an image</html>")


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
async def test_modifier_orchestrator_immich_memory_enriches_and_avoids_repeat() -> None:
    """Selects unseen Immich photo, enriches via Nominatim + Open-Meteo, and attaches DigestPhoto."""
    mock_weather = MagicMock(spec=OpenWeatherClient)
    mock_immich = MagicMock(spec=ImmichClient)
    mock_immich.list_album_images = AsyncMock(
        return_value=(
            ImmichAsset(
                asset_id="asset-old",
                shot_date=date(2023, 5, 1),
                lat=55.7,
                lon=37.5,
                exif_city="Москва",
                exif_country="Россия",
                description="",
            ),
            ImmichAsset(
                asset_id="asset-fresh",
                shot_date=date(2024, 7, 14),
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

    recent_blobs = ['{"modifiers": ["immich_memory"], "immich_asset_id": "asset-old"}']
    assert extract_recent_immich_ids(recent_blobs) == frozenset({"asset-old"})

    orchestrator = ModifierOrchestrator(
        weather_client=mock_weather,
        climate_client=mock_climate,
        immich_client=mock_immich,
        immich_album_id="alb-1",
        reverse_geocoder=mock_geo,
        min_modifiers=1,
        max_modifiers=1,
    )
    bundle = await orchestrator.prefetch_bundle(
        current_snap=None,
        target_date=date(2026, 12, 18),
        recent_weather_json=recent_blobs,
    )
    assert bundle.active_kind_values == ("immich_memory",)
    assert bundle.photo is not None
    assert bundle.photo.asset_id == "asset-fresh"
    assert bundle.photo.image_bytes == b"\xff\xd8\xffJPEGDATA"
    assert "14.07.2024" in bundle.photo.caption
    assert "Парк Горького &amp; Набережная" in bundle.photo.caption
    prompt_text = "\n".join(bundle.to_prompt_lines())
    assert "14 июля 2024" in prompt_text
    assert "Парк Горького & Набережная, Якиманка" in prompt_text
    assert "+21.4°C" in prompt_text


@pytest.mark.asyncio
async def test_world_city_modifier_passes_low_elevation_without_threshold() -> None:
    """Verifies elevation is always passed verbatim to the LLM without threshold filtering."""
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
    weather_client = MagicMock(spec=OpenWeatherClient)
    weather_client.get_by_coords = AsyncMock(
        return_value=WeatherSnapshot(
            label="Kirov",
            city_name="Kirov",
            temp_c=-3,
            feels_like_c=-8,
            description="снег",
            wind_speed_ms=4,
            wind_advice_key="calm",
            humidity_pct=80,
            pressure_hpa=1008,
            sunrise_utc=None,
            sunset_utc=None,
            daylight_hm="6 ч 30 мин",
            lat=58.60,
            lon=49.66,
        )
    )
    orchestrator = ModifierOrchestrator(
        weather_client=weather_client,
        world_cities=catalog,
        min_modifiers=1,
        max_modifiers=1,
    )
    bundle = await orchestrator.prefetch_bundle(
        current_snap=None,
        target_date=date(2026, 12, 19),
        recent_weather_json=[],
    )
    assert len(bundle.payloads) == 1
    assert "высота 150 м" in bundle.payloads[0].fact_line
