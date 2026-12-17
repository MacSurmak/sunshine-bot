"""Geophysical telemetry (NOAA Kp-index), exact daylight delta math, and curated world spots.

Responsibility:
    Enriches morning digests with cartographer-friendly real-world geo signals:
    1. Exact astronomical daylight change vs yesterday (`compute_daylight_delta_minutes`).
    2. Live planetary geomagnetic Kp-index from NOAA SWPC (free, no API key, fail-safe).
    3. Curated catalog of geographically diverse world spots (`WORLD_SPOTS`) for the
       agentic `get_world_spot_weather` tool.

Invariants:
    - Zero synchronous HTTP calls; strictly reuses the shared `httpx.AsyncClient`.
    - NOAA SWPC network failures never break digest generation (returns `None`).
    - All astronomical math uses pure stdlib `math` with clamped polar-day/night bounds.

Dependencies:
    dataclasses, datetime, math, secrets, typing, httpx, loguru.

Extension Point:
    Expand `WORLD_SPOTS` or add Phase 2 Open-Meteo historical weather lookups here.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from datetime import date, timedelta
from http import HTTPStatus
from typing import Final

import httpx
from loguru import logger

_NOAA_KP_URL: Final[str] = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
_SOLAR_ZENITH_RAD: Final[float] = math.radians(90.833)
_MINUTES_PER_DAY: Final[float] = 1440.0
_DAYS_PER_YEAR: Final[float] = 365.0
_KP_MIN_ROWS: Final[int] = 2
_KP_STORM_THRESHOLD: Final[float] = 5.0
_KP_UNSETTLED_THRESHOLD: Final[float] = 4.0


@dataclass(frozen=True)
class WorldSpot:
    """Geographically interesting point on Earth for the random world spot digest feature."""

    name: str
    region: str
    lat: float
    lon: float
    geo_hint: str


WORLD_SPOTS: Final[tuple[WorldSpot, ...]] = (
    WorldSpot("Ушуая", "Огненная Земля, Аргентина", -54.8019, -68.3030, "один из самых южных городов планеты у пролива Бигл"),
    WorldSpot("Лонгйир", "Шпицберген, Норвегия", 78.2232, 15.6267, "78° с.ш., зона полярной ночи и вечной мерзлоты"),
    WorldSpot("Рейкьявик", "Исландия", 64.1466, -21.9426, "самая северная столица суверенного государства на границе литосферных плит"),
    WorldSpot("Тромсё", "Северная Норвегия", 69.6492, 18.9553, "за Полярным кругом, но согрет Северо-Атлантическим течением"),
    WorldSpot("Нуук", "Гренландия", 64.1814, -51.7216, "столица у фьордов на юго-западном краю крупнейшего острова Земли"),
    WorldSpot("Петропавловск-Камчатский", "Камчатка", 53.0195, 158.6505, "у Авачинской бухты на краю Тихоокеанского огненного кольца"),
    WorldSpot("Якутск", "Якутия", 62.0355, 129.6755, "крупнейший город на сплошной вечной мерзлоте с резким континентальным климатом"),
    WorldSpot("Териберка", "Кольский полуостров", 69.1642, 35.1419, "выход к незамерзающему Баренцеву морю на 69° с.ш."),
    WorldSpot("Тикси", "Якутия, море Лаптевых", 71.6366, 128.8689, "арктический порт на 71° с.ш. рядом с дельтой Лены"),
    WorldSpot("Владивосток", "Приморье", 43.1155, 131.8855, "на сопках полуострова Муравьёва-Амурского на широте Сочи"),
    WorldSpot("Южно-Сахалинск", "Сахалин", 46.9591, 142.7380, "в межгорной Сусунайской долине у Охотского моря"),
    WorldSpot("Иркутск", "Прибайкалье", 52.2869, 104.3050, "на Ангаре рядом с глубочайшим озером планеты"),
    WorldSpot("Пунта-Аренас", "Патагония, Чили", -53.1638, -70.9171, "на берегу Магелланова пролива в зоне «неистовых пятидесятых»"),
    WorldSpot("Сан-Педро-де-Атакама", "пустыня Атакама, Чили", -22.9087, -68.1997, "высокогорное плато на 2400 м в самой сухой неполярной пустыне мира"),
    WorldSpot("Куско", "Анды, Перу", -13.5319, -71.9675, "высокогорный город на 3400 м над уровнем моря"),
    WorldSpot("Кито", "Эквадор", -0.1807, -78.4678, "почти точно на экваторе на высоте 2850 м в Андах"),
    WorldSpot("Кейптаун", "ЮАР", -33.9249, 18.4241, "у подножия Столовой горы рядом с мысом Доброй Надежды"),
    WorldSpot("Квинстаун", "Южный остров, Новая Зеландия", -45.0312, 168.6626, "на 45° ю.ш. у ледникового озера Уакатипу и Южных Альп"),
    WorldSpot("Хобарт", "Тасмания, Австралия", -42.8821, 147.3272, "островная столица в Южном океане на 42° ю.ш."),
    WorldSpot("Саппоро", "Хоккайдо, Япония", 43.0618, 141.3545, "один из самых снежных миллионников мира"),
    WorldSpot("Торсхавн", "Фарерские острова", 62.0079, -6.7910, "в Северной Атлантике с почти постоянным морским ветром"),
    WorldSpot("Берген", "Западная Норвегия", 60.3913, 5.3221, "один из самых дождливых городов Европы среди фьордов"),
    WorldSpot("Фэрбанкс", "Аляска, США", 64.8378, -147.7164, "в глубине Аляски прямо под овалом полярных сияний"),
    WorldSpot("Уткиагвик", "Северная Аляска", 71.2906, -156.7886, "71° с.ш. на берегу Чукотского моря и моря Бофорта"),
    WorldSpot("Катманду", "Непал", 27.7172, 85.3240, "в гималайской котловине на высоте 1400 м"),
    WorldSpot("Церматт", "Вале, Швейцария", 46.0207, 7.7491, "альпийская долина на 1600 м у пирамиды Маттерхорна"),
    WorldSpot("Барилоче", "Патагонские Анды, Аргентина", -41.1335, -71.3103, "ледниковые озёра Анд на 41° ю.ш."),
    WorldSpot("Гонолулу", "Оаху, Гавайи", 21.3069, -157.8583, "вулканический архипелаг посреди Тихого океана"),
)


def pick_random_world_spot() -> WorldSpot:
    """Selects a uniformly random world spot using cryptographic randomness."""
    return secrets.choice(WORLD_SPOTS)


def _daylight_minutes(lat: float, target_date: date) -> float:
    """Approximates astronomical daylight duration in minutes for a latitude and date."""
    day_of_year = target_date.timetuple().tm_yday
    declination = math.radians(
        23.44 * math.sin(2.0 * math.pi * (day_of_year - 81) / _DAYS_PER_YEAR)
    )
    lat_rad = math.radians(max(-89.9, min(89.9, lat)))
    cos_hour_angle = (
        math.cos(_SOLAR_ZENITH_RAD) - math.sin(lat_rad) * math.sin(declination)
    ) / (math.cos(lat_rad) * math.cos(declination))

    if cos_hour_angle <= -1.0:
        return _MINUTES_PER_DAY
    if cos_hour_angle >= 1.0:
        return 0.0
    hour_angle_rad = math.acos(cos_hour_angle)
    return 2.0 * math.degrees(hour_angle_rad) * 4.0


def compute_daylight_delta_minutes(lat: float, target_date: date) -> int:
    """Returns rounded change in daylight minutes compared to the previous day."""
    today_min = _daylight_minutes(lat, target_date)
    yesterday_min = _daylight_minutes(lat, target_date - timedelta(days=1))
    return round(today_min - yesterday_min)


def describe_kp_index(kp: float) -> str:
    """Formats a human-readable Russian geomagnetic summary for NOAA Kp-index."""
    if kp >= _KP_STORM_THRESHOLD:
        return f"Kp {kp:.1f} (магнитная буря — возможны полярные сияния на севере)"
    if kp >= _KP_UNSETTLED_THRESHOLD:
        return f"Kp {kp:.1f} (возмущённая магнитосфера, повышенный шанс сияния в северных широтах)"
    return f"Kp {kp:.1f} (спокойная магнитосфера)"


class GeoTelemetryClient:
    """Async client for free NOAA SWPC planetary geomagnetic Kp-index."""

    def __init__(self, http_client: httpx.AsyncClient, *, timeout_sec: float = 5.0) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec

    async def get_latest_kp_index(self) -> float | None:
        """Fetches the latest 3-hour planetary Kp-index from NOAA SWPC (fail-safe None)."""
        try:
            response = await self._http.get(_NOAA_KP_URL, timeout=self._timeout_sec)
        except httpx.HTTPError as exc:
            logger.debug("NOAA Kp-index fetch skipped: {}", exc)
            return None

        if response.status_code != HTTPStatus.OK:
            logger.debug("NOAA Kp-index returned HTTP {}", response.status_code)
            return None

        kp_val: float | None = None
        try:
            payload = response.json()
            if isinstance(payload, list) and len(payload) >= _KP_MIN_ROWS:
                last_row = payload[-1]
                if isinstance(last_row, list) and len(last_row) >= _KP_MIN_ROWS:
                    kp_val = float(last_row[1])
                elif isinstance(last_row, dict) and "Kp" in last_row:
                    kp_val = float(last_row["Kp"])
        except (ValueError, TypeError, KeyError) as exc:
            logger.debug("NOAA Kp-index parse skipped: {}", exc)
        return kp_val
