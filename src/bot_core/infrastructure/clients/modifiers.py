"""External data clients for algorithmic digest modifiers (Open-Meteo 30-year climate normal & Earth-science RSS).

Responsibility:
    Provides fail-safe async pre-fetch clients for Phase 1 digest modifiers:
    1. `ClimateAnomalyClient`: computes today's temperature anomaly relative to the
       30-year WMO climatological normal (1991-2020) via Open-Meteo Archive API
       (free, no API key), with per-instance bounded memoization.
    2. `EarthNewsClient`: fetches and parses real scientific RSS/Atom feeds
       (NASA Earth Observatory, ESA Earth Observation, NOAA News, Phys.org Earth)
       using stdlib `xml.etree.ElementTree`, returning strictly source-grounded
       items without LLM hallucination.

Invariants:
    - Zero synchronous HTTP calls; strictly reuses the injected `httpx.AsyncClient`.
    - Zero module-level mutable state (`NO-GLOBAL-MUTABLE-STATE`).
    - All external network or parse failures are isolated and return `None` / `()`
      so a single upstream outage never blocks digest generation.

Dependencies:
    asyncio, dataclasses, datetime, html, http, re, secrets, statistics, typing,
    xml.etree.ElementTree, httpx, loguru.

Extension Point:
    Add Phase 2 Immich + OSM Overpass + historical-weather pre-fetch clients in
    a dedicated sibling module.
"""

from __future__ import annotations

import asyncio
import html
import re
import secrets
import statistics
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, timedelta
from http import HTTPStatus
from typing import Final
from urllib.parse import quote

import httpx
from loguru import logger

type _JsonScalar = str | int | float | bool | None
type _JsonValue = _JsonScalar | list[_JsonValue] | dict[str, _JsonValue]

_OPEN_METEO_ARCHIVE_URL: Final[str] = "https://archive-api.open-meteo.com/v1/archive"
_CLIMATE_START_YEAR: Final[int] = 1991
_CLIMATE_END_YEAR: Final[int] = 2020
_CLIMATE_WINDOW_DAYS: Final[int] = 3
_CLIMATE_MIN_SAMPLES: Final[int] = 10
_CLIMATE_CACHE_MAX_ENTRIES: Final[int] = 64
_FEB_MONTH: Final[int] = 2
_LEAP_DAY: Final[int] = 29
_NON_LEAP_FEB_DAY: Final[int] = 28

_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_MAX_SUMMARY_CHARS: Final[int] = 260
_ATOM_NS: Final[str] = "{http://www.w3.org/2005/Atom}"
_WIKI_RU_SUMMARY_URL: Final[str] = "https://ru.wikipedia.org/api/rest_v1/page/summary/{title}"
_WIKI_EN_SUMMARY_URL: Final[str] = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
_WIKI_ON_THIS_DAY_URL: Final[str] = (
    "https://ru.wikipedia.org/api/rest_v1/feed/onthisday/events/{month:02d}/{day:02d}"
)
_WIKI_USER_AGENT: Final[str] = "sunshine-bot/1.0 (personal weather digest)"
_WIKI_MAX_CHARS: Final[int] = 260
_ON_THIS_DAY_MAX_CHARS: Final[int] = 240
_ON_THIS_DAY_CACHE_MAX_ENTRIES: Final[int] = 32
_ON_THIS_DAY_DEFAULT_SAMPLE: Final[int] = 5
_ON_THIS_DAY_KEY_PREFIX_LEN: Final[int] = 40

DEFAULT_EARTH_NEWS_FEEDS: Final[tuple[tuple[str, str], ...]] = (
    ("NASA Earth Observatory", "https://earthobservatory.nasa.gov/feeds/earth-observatory.rss"),
    ("ESA Earth Observation", "https://www.esa.int/rssfeed/Our_Activities/Observing_the_Earth"),
    ("NOAA News", "https://www.noaa.gov/rss/news.xml"),
    ("Phys.org Earth", "https://phys.org/rss-feed/earth-news/"),
)


@dataclass(frozen=True)
class ClimateAnomalySnapshot:
    """Comparison of current temperature against the 30-year WMO climatological normal."""

    normal_temp_c: float
    current_temp_c: float
    delta_c: float
    sample_days: int
    period_label: str

    def to_fact_line(self, location_label: str) -> str:
        """Formats a concise Russian factual line for the LLM context."""
        sign = "+" if self.delta_c >= 0 else ""
        direction = "теплее" if self.delta_c >= 0 else "холоднее"
        return (
            f"Климатическая норма для «{location_label}» ({self.period_label}): "
            f"среднесуточная норма {self.normal_temp_c:+.1f}°C; сейчас {self.current_temp_c:+.0f}°C "
            f"({sign}{self.delta_c:.1f}°C, {direction} 30-летней нормы)"
        )


@dataclass(frozen=True)
class HistoricalDayWeather:
    """Historical daily weather summary for a specific past date and coordinate."""

    target_date: date
    temp_mean_c: float
    temp_max_c: float | None
    temp_min_c: float | None
    precipitation_mm: float | None

    def to_russian_summary(self) -> str:
        """Formats concise Russian historical weather metrics for LLM context."""
        parts: list[str] = [f"средняя {self.temp_mean_c:+.1f}°C"]
        if self.temp_max_c is not None and self.temp_min_c is not None:
            parts.append(f"от {self.temp_min_c:+.1f}°C до {self.temp_max_c:+.1f}°C")
        if self.precipitation_mm is not None and self.precipitation_mm > 0.0:
            parts.append(f"осадки {self.precipitation_mm:.1f} мм")
        return ", ".join(parts)


@dataclass(frozen=True)
class EarthNewsItem:
    """Single verified scientific news item parsed from an authoritative RSS/Atom feed."""

    source: str
    title: str
    summary: str
    link: str

    def to_fact_line(self) -> str:
        """Formats a source-grounded factual summary line without raw URLs."""
        if self.summary:
            return f"[{self.source}] {self.title} — {self.summary}"
        return f"[{self.source}] {self.title}"


def _clean_feed_text(raw: str, *, max_len: int = _MAX_SUMMARY_CHARS) -> str:
    """Strips HTML tags, unescapes entities, and normalizes whitespace."""
    unescaped = html.unescape(raw)
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    normalized = _WHITESPACE_RE.sub(" ", no_tags).strip()
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max_len - 1].rstrip() + "…"


def _date_within_calendar_window(
    iso_date: str,
    target_date: date,
    *,
    window_days: int = _CLIMATE_WINDOW_DAYS,
) -> bool:
    """Checks whether `YYYY-MM-DD` falls within `+-window_days` of `target_date`'s month/day."""
    try:
        parsed = date.fromisoformat(iso_date)
    except ValueError:
        return False
    # Map both dates onto a fixed non-leap reference year (2001) handling Feb 29 cleanly.
    ref_day = _NON_LEAP_FEB_DAY if (parsed.month == _FEB_MONTH and parsed.day == _LEAP_DAY) else parsed.day
    target_day = (
        _NON_LEAP_FEB_DAY
        if (target_date.month == _FEB_MONTH and target_date.day == _LEAP_DAY)
        else target_date.day
    )
    ref_parsed = date(2001, parsed.month, ref_day)
    ref_target = date(2001, target_date.month, target_day)
    diff = abs((ref_parsed - ref_target).days)
    wrap_diff = min(diff, 365 - diff)
    return wrap_diff <= window_days


def parse_earth_news_feed(xml_text: str, *, source: str) -> list[EarthNewsItem]:
    """Parses RSS 2.0 or Atom XML text into normalized `EarthNewsItem` records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    items: list[EarthNewsItem] = []
    # RSS 2.0 `<channel><item>`
    for node in root.findall(".//item"):
        raw_title = node.findtext("title")
        raw_desc = node.findtext("description")
        raw_link = node.findtext("link")
        title = _clean_feed_text(raw_title if raw_title is not None else "", max_len=180)
        summary = _clean_feed_text(raw_desc if raw_desc is not None else "")
        link = raw_link.strip() if raw_link is not None else ""
        if title:
            items.append(EarthNewsItem(source=source, title=title, summary=summary, link=link))

    if items:
        return items

    # Atom `<entry>`
    for entry in root.findall(f".//{_ATOM_NS}entry"):
        raw_title = entry.findtext(f"{_ATOM_NS}title")
        raw_summary = entry.findtext(f"{_ATOM_NS}summary")
        if raw_summary is None:
            raw_summary = entry.findtext(f"{_ATOM_NS}content")
        title = _clean_feed_text(raw_title if raw_title is not None else "", max_len=180)
        summary = _clean_feed_text(raw_summary if raw_summary is not None else "")
        link_el = entry.find(f"{_ATOM_NS}link")
        link = link_el.attrib.get("href", "").strip() if link_el is not None else ""
        if title:
            items.append(EarthNewsItem(source=source, title=title, summary=summary, link=link))

    return items


class ClimateAnomalyClient:
    """Async Open-Meteo Archive client computing 30-year climatological temperature normals."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        timeout_sec: float = 10.0,
    ) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec
        self._cache: dict[tuple[float, float, int, int], tuple[float, int]] = {}

    async def get_temperature_anomaly(
        self,
        *,
        lat: float,
        lon: float,
        target_date: date,
        current_temp_c: float,
    ) -> ClimateAnomalySnapshot | None:
        """Returns 30-year normal comparison for `(lat, lon, target_date)` or `None` on failure."""
        cache_key = (round(lat, 2), round(lon, 2), target_date.month, target_date.day)
        cached = self._cache.get(cache_key)
        if cached is None:
            computed = await self._fetch_normal_mean(lat=lat, lon=lon, target_date=target_date)
            if computed is None:
                return None
            if len(self._cache) >= _CLIMATE_CACHE_MAX_ENTRIES:
                self._cache.clear()
            self._cache[cache_key] = computed
            cached = computed

        normal_mean, sample_days = cached
        delta_c = round(current_temp_c - normal_mean, 1)
        return ClimateAnomalySnapshot(
            normal_temp_c=round(normal_mean, 1),
            current_temp_c=current_temp_c,
            delta_c=delta_c,
            sample_days=sample_days,
            period_label=f"{_CLIMATE_START_YEAR}–{_CLIMATE_END_YEAR}",
        )

    async def _fetch_normal_mean(
        self,
        *,
        lat: float,
        lon: float,
        target_date: date,
    ) -> tuple[float, int] | None:
        """Fetches 1991-2020 daily means from Open-Meteo Archive and averages the date window."""
        params: dict[str, str | float] = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": f"{_CLIMATE_START_YEAR}-01-01",
            "end_date": f"{_CLIMATE_END_YEAR}-12-31",
            "daily": "temperature_2m_mean",
            "timezone": "UTC",
        }
        try:
            response = await self._http.get(
                _OPEN_METEO_ARCHIVE_URL,
                params=params,
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            logger.debug("Open-Meteo climate archive fetch skipped: {}", exc)
            return None

        if response.status_code != HTTPStatus.OK:
            logger.debug("Open-Meteo climate archive returned HTTP {}", response.status_code)
            return None

        matching = _extract_matching_temps(response, target_date)
        if len(matching) < _CLIMATE_MIN_SAMPLES:
            return None
        return statistics.fmean(matching), len(matching)

    async def fetch_day_weather(
        self,
        *,
        lat: float,
        lon: float,
        target_date: date,
        today: date,
    ) -> HistoricalDayWeather | None:
        """Fetches historical daily weather for a past `target_date` via Open-Meteo Archive."""
        if target_date >= today:
            return None
        iso_day = target_date.isoformat()
        params: dict[str, str | float] = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": iso_day,
            "end_date": iso_day,
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        }
        try:
            response = await self._http.get(
                _OPEN_METEO_ARCHIVE_URL,
                params=params,
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            logger.debug("Open-Meteo historical day fetch skipped: {}", exc)
            return None

        if response.status_code != HTTPStatus.OK:
            logger.debug("Open-Meteo historical day returned HTTP {}", response.status_code)
            return None

        return _extract_historical_day(response, target_date)


def _first_daily_float(daily: dict[str, _JsonValue], key: str) -> float | None:
    raw_list = daily.get(key)
    if not isinstance(raw_list, list) or not raw_list:
        return None
    val = raw_list[0]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _extract_historical_day(
    response: httpx.Response,
    target_date: date,
) -> HistoricalDayWeather | None:
    try:
        payload: _JsonValue = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return None
    mean_c = _first_daily_float(daily, "temperature_2m_mean")
    if mean_c is None:
        return None
    return HistoricalDayWeather(
        target_date=target_date,
        temp_mean_c=round(mean_c, 1),
        temp_max_c=_first_daily_float(daily, "temperature_2m_max"),
        temp_min_c=_first_daily_float(daily, "temperature_2m_min"),
        precipitation_mm=_first_daily_float(daily, "precipitation_sum"),
    )


class EarthNewsClient:
    """Async RSS/Atom client for curated scientific Earth-observation and cartography news."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        feeds: tuple[tuple[str, str], ...] = DEFAULT_EARTH_NEWS_FEEDS,
        timeout_sec: float = 8.0,
    ) -> None:
        self._http = http_client
        self._feeds = feeds
        self._timeout_sec = timeout_sec

    async def _fetch_single_feed(self, source: str, url: str) -> list[EarthNewsItem]:
        try:
            response = await self._http.get(url, timeout=self._timeout_sec, follow_redirects=True)
        except httpx.HTTPError as exc:
            logger.debug("EarthNews feed '{}' fetch skipped: {}", source, exc)
            return []
        if response.status_code != HTTPStatus.OK:
            logger.debug("EarthNews feed '{}' returned HTTP {}", source, response.status_code)
            return []
        return parse_earth_news_feed(response.text, source=source)

    async def pick_recent_item(
        self,
        *,
        exclude_titles: frozenset[str] = frozenset(),
    ) -> EarthNewsItem | None:
        """Fetches curated scientific feeds concurrently and picks one fresh article."""
        if not self._feeds:
            return None
        tasks = [self._fetch_single_feed(source, url) for source, url in self._feeds]
        raw_batches = await asyncio.gather(*tasks, return_exceptions=True)

        candidates: list[EarthNewsItem] = []
        seen_titles: set[str] = set()
        for batch in raw_batches:
            if not isinstance(batch, list):
                continue
            for item in batch[:5]:
                norm_title = item.title.strip().lower()
                if norm_title in seen_titles:
                    continue
                seen_titles.add(norm_title)
                candidates.append(item)

        if not candidates:
            return None
        fresh = [item for item in candidates if item.title not in exclude_titles]
        pool = fresh if fresh else candidates
        return secrets.choice(pool)


def compute_calendar_window_dates(target_date: date, *, window_days: int = _CLIMATE_WINDOW_DAYS) -> tuple[date, date]:
    """Helper returning `(start, end)` around `target_date` for diagnostics and tests."""
    return target_date - timedelta(days=window_days), target_date + timedelta(days=window_days)


def _extract_matching_temps(response: httpx.Response, target_date: date) -> list[float]:
    """Parses Open-Meteo Archive JSON and extracts temperatures within the calendar window."""
    try:
        payload = response.json()
    except ValueError as exc:
        logger.debug("Open-Meteo climate archive JSON parse skipped: {}", exc)
        return []
    if not isinstance(payload, dict):
        return []
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return []
    dates_raw = daily.get("time")
    temps_raw = daily.get("temperature_2m_mean")
    if not isinstance(dates_raw, list) or not isinstance(temps_raw, list):
        return []
    return [
        float(temp_val)
        for iso_day, temp_val in zip(dates_raw, temps_raw, strict=False)
        if (
            isinstance(iso_day, str)
            and isinstance(temp_val, (int, float))
            and _date_within_calendar_window(iso_day, target_date)
        )
    ]


class WikiSummaryClient:
    """Fail-safe Wikipedia REST API client querying Russian Wikipedia first, then English."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        timeout_sec: float = 5.0,
    ) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec

    async def _fetch_summary_from(self, url_template: str, cleaned_title: str) -> str | None:
        url = url_template.format(title=quote(cleaned_title.replace(" ", "_"), safe=""))
        try:
            response = await self._http.get(
                url,
                headers={"User-Agent": _WIKI_USER_AGENT},
                timeout=self._timeout_sec,
                follow_redirects=True,
            )
        except httpx.HTTPError as exc:
            logger.debug("Wiki summary fetch skipped for '{}': {}", cleaned_title, exc)
            return None
        return _extract_wiki_summary(response)

    async def get_summary(self, title: str) -> str | None:
        """Returns a clean 1-2 sentence summary (RU Wikipedia first, EN fallback) or `None`."""
        cleaned = title.strip()
        if not cleaned:
            return None
        ru_summary = await self._fetch_summary_from(_WIKI_RU_SUMMARY_URL, cleaned)
        if ru_summary is not None:
            return ru_summary
        return await self._fetch_summary_from(_WIKI_EN_SUMMARY_URL, cleaned)


def _extract_wiki_summary(response: httpx.Response) -> str | None:
    if response.status_code != HTTPStatus.OK:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("type") == "disambiguation":
        return None
    extract = payload.get("extract")
    if not isinstance(extract, str) or not extract.strip():
        return None
    return _clean_feed_text(extract, max_len=_WIKI_MAX_CHARS)


@dataclass(frozen=True)
class OnThisDayEvent:
    """Single verified historical event for today's calendar date from Russian Wikipedia."""

    year: int
    text: str

    @property
    def dedup_key(self) -> str:
        """Stable key for anti-repeat exclusion across consecutive digests."""
        return f"{self.year}:{self.text[:_ON_THIS_DAY_KEY_PREFIX_LEN]}"

    def to_fact_line(self) -> str:
        """Formats a concise Russian factual line with the exact year."""
        return f"{self.year} год: {self.text}"


def parse_on_this_day_payload(payload: _JsonValue) -> tuple[OnThisDayEvent, ...]:
    """Parses Russian Wikipedia On This Day JSON into verified `OnThisDayEvent` records."""
    if not isinstance(payload, dict):
        return ()
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        return ()
    parsed: list[OnThisDayEvent] = []
    for entry in raw_events:
        if not isinstance(entry, dict):
            continue
        raw_year = entry.get("year")
        raw_text = entry.get("text")
        if not isinstance(raw_year, int) or raw_year <= 0 or not isinstance(raw_text, str):
            continue
        cleaned = _clean_feed_text(raw_text, max_len=_ON_THIS_DAY_MAX_CHARS)
        if cleaned:
            parsed.append(OnThisDayEvent(year=raw_year, text=cleaned))
    return tuple(parsed)


class OnThisDayClient:
    """Fail-safe client fetching Russian Wikipedia 'On This Day' events (zero string heuristics)."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        timeout_sec: float = 6.0,
    ) -> None:
        self._http = http_client
        self._timeout_sec = timeout_sec
        self._cache: dict[tuple[int, int], tuple[OnThisDayEvent, ...]] = {}

    async def _fetch_events_for_day(self, month: int, day: int) -> tuple[OnThisDayEvent, ...]:
        cache_key = (month, day)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        url = _WIKI_ON_THIS_DAY_URL.format(month=month, day=day)
        try:
            response = await self._http.get(
                url,
                headers={"User-Agent": _WIKI_USER_AGENT},
                timeout=self._timeout_sec,
                follow_redirects=True,
            )
        except httpx.HTTPError as exc:
            logger.debug("OnThisDay fetch failed for {:02d}-{:02d}: {}", month, day, exc)
            return ()
        if response.status_code != HTTPStatus.OK:
            logger.debug("OnThisDay HTTP {} for {:02d}-{:02d}", response.status_code, month, day)
            return ()
        try:
            payload: _JsonValue = response.json()
        except ValueError:
            return ()
        events = parse_on_this_day_payload(payload)
        if events:
            if len(self._cache) >= _ON_THIS_DAY_CACHE_MAX_ENTRIES:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            self._cache[cache_key] = events
        return events

    async def sample_events(
        self,
        target_date: date,
        *,
        count: int = _ON_THIS_DAY_DEFAULT_SAMPLE,
        exclude_keys: frozenset[str] = frozenset(),
    ) -> tuple[OnThisDayEvent, ...]:
        """Returns up to `count` random verified events so the Planner LLM picks semantically."""
        events = await self._fetch_events_for_day(target_date.month, target_date.day)
        if not events:
            return ()
        fresh = [ev for ev in events if ev.dedup_key not in exclude_keys]
        pool = fresh if fresh else list(events)
        shuffled = list(pool)
        for idx in range(len(shuffled) - 1, 0, -1):
            swap_idx = secrets.randbelow(idx + 1)
            shuffled[idx], shuffled[swap_idx] = shuffled[swap_idx], shuffled[idx]
        return tuple(shuffled[: max(1, count)])
