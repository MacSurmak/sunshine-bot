"""Unit tests for OSM Nominatim reverse-geocoding levels and OWM smart city disambiguation."""

from __future__ import annotations

import httpx
import pytest
from pydantic import SecretStr

from bot_core.infrastructure.clients.nominatim import PlaceLevel, ReverseGeocoderClient
from bot_core.infrastructure.clients.openweather import (
    GeoCandidate,
    OpenWeatherClient,
    resolve_city_candidates,
)


@pytest.mark.asyncio
async def test_nominatim_extracts_spot_district_city_hierarchy() -> None:
    """Extracts deduplicated spot -> district -> city levels from Nominatim zoom-18 JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/reverse"
        assert request.url.params.get("zoom") == "18"
        return httpx.Response(
            200,
            json={
                "name": "Главное здание МГУ",
                "address": {
                    "university": "МГУ имени М.В. Ломоносова",
                    "suburb": "Раменки",
                    "city": "Москва",
                    "country": "Россия",
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        geocoder = ReverseGeocoderClient(http_client=client)
        levels = await geocoder.reverse_levels(lat=55.7029, lon=37.5308, lang="ru")

    assert levels == [
        PlaceLevel(kind="spot", label="Главное здание МГУ"),
        PlaceLevel(kind="district", label="Раменки"),
        PlaceLevel(kind="city", label="Москва"),
    ]


@pytest.mark.asyncio
async def test_nominatim_skips_numeric_house_name_and_deduplicates_levels() -> None:
    """Numeric house names fall back to address POI keys and identical labels collapse."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "name": "14",
                "address": {
                    "neighbourhood": "Киров",
                    "suburb": "Киров",
                    "city": "Киров",
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        geocoder = ReverseGeocoderClient(http_client=client)
        levels = await geocoder.reverse_levels(lat=58.6035, lon=49.6680, lang="ru")

    assert levels == [PlaceLevel(kind="spot", label="Киров")]


@pytest.mark.asyncio
async def test_nominatim_returns_empty_on_http_error() -> None:
    """Fail-safe Nominatim client returns empty list on non-200 responses."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        geocoder = ReverseGeocoderClient(http_client=client)
        levels = await geocoder.reverse_levels(lat=55.7, lon=37.5, lang="ru")

    assert levels == []


@pytest.mark.asyncio
async def test_openweather_geocode_city_deduplicates_nearby_points() -> None:
    """Direct geocoding localizes names and collapses duplicate coordinates within 0.25 deg."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/geo/1.0/direct"
        return httpx.Response(
            200,
            json=[
                {
                    "name": "Kirov",
                    "local_names": {"ru": "Киров"},
                    "lat": 58.6035,
                    "lon": 49.6680,
                    "country": "RU",
                    "state": "Kirov Oblast",
                },
                {
                    "name": "Kirov",
                    "local_names": {"ru": "Киров"},
                    "lat": 58.6100,
                    "lon": 49.6700,
                    "country": "RU",
                    "state": "Kirov Oblast",
                },
                {
                    "name": "Kirov",
                    "local_names": {"ru": "Киров"},
                    "lat": 54.0868,
                    "lon": 34.3025,
                    "country": "RU",
                    "state": "Kaluga Oblast",
                },
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        owm = OpenWeatherClient(http_client=client, api_key=SecretStr("test-key"))
        candidates = await owm.geocode_city("Киров", lang="ru")

    assert len(candidates) == 2
    assert candidates[0].state == "Kirov Oblast"
    assert candidates[1].state == "Kaluga Oblast"


def test_resolve_city_candidates_disambiguates_only_real_homonyms() -> None:
    """Avoids disambiguation spam when a single RU city matches, but triggers for 2+ RU homonyms."""
    kirov_kirov = GeoCandidate("Киров", "Кировская область", "RU", 58.6035, 49.6680)
    kirov_kaluga = GeoCandidate("Киров", "Калужская область", "RU", 54.0868, 34.3025)
    moscow_ru = GeoCandidate("Москва", "Москва", "RU", 55.7558, 37.6173)
    moscow_us = GeoCandidate("Москва", "Idaho", "US", 46.7324, -117.0002)

    # Single RU match beats foreign homonym without asking
    winner, options = resolve_city_candidates("Москва", [moscow_ru, moscow_us])
    assert winner == moscow_ru
    assert options == []

    # Two distinct RU cities trigger disambiguation buttons
    winner2, options2 = resolve_city_candidates("Киров", [kirov_kirov, kirov_kaluga])
    assert winner2 is None
    assert options2 == [kirov_kirov, kirov_kaluga]

    # Explicit comma-qualified query resolves immediately
    winner3, options3 = resolve_city_candidates("Киров, Калужская", [kirov_kaluga, kirov_kirov])
    assert winner3 == kirov_kaluga
    assert options3 == []


@pytest.mark.asyncio
async def test_nominatim_preserves_enclosing_area_for_small_village() -> None:
    """Small village without city/town keeps its municipality/county as an area level."""
    payload = {
        "name": "",
        "address": {
            "village": "Толстоухово",
            "county": "Калязинский муниципальный округ",
            "state": "Тверская область",
        },
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        geocoder = ReverseGeocoderClient(http)
        levels = await geocoder.reverse_levels(lat=57.24, lon=37.86, lang="ru")

    assert levels == [
        PlaceLevel(kind="city", label="Толстоухово"),
        PlaceLevel(kind="area", label="Калязинский муниципальный округ"),
    ]
