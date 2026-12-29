"""Route clustering, stay-point formatting, and day-group selection helpers for Immich memories.

Responsibility:
    Pure helpers for clustering GPS photo captures into Haversine stay points,
    formatting Nominatim place hierarchy levels, assembling slideshow captions,
    and sampling unrepeated memory days.

Invariants:
    - Pure deterministic helpers (except `pick_random_day_group` using `secrets`).
    - Zero external network calls or module-level mutable state.

Dependencies:
    dataclasses, datetime, secrets, typing, bot_core.domain.formatting,
    bot_core.infrastructure.clients.immich, bot_core.infrastructure.clients.nominatim.

Extension Point:
    Extend route clustering thresholds or caption formatting here.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from bot_core.domain.formatting import haversine_meters
from bot_core.infrastructure.clients.immich import ImmichAsset
from bot_core.infrastructure.clients.nominatim import PlaceLevel

_STAY_POINT_RADIUS_M: Final[float] = 500.0
_MAX_ROUTE_STOPS: Final[int] = 6

@dataclass(frozen=True)
class DayRouteStop:
    """Clustered GPS stay-point stop for a single calendar day in Immich."""

    centroid_lat: float
    centroid_lon: float
    start_time: datetime | None
    end_time: datetime | None
    photo_count: int
    exif_city: str
    exif_country: str


@dataclass(frozen=True)
class ResolvedStop:
    """Geocoded day-route stop ready for chronological Russian rendering."""

    label: str
    start_time: datetime | None
    end_time: datetime | None
    photo_count: int


def format_place_from_levels(
    *,
    levels: list[PlaceLevel],
    exif_city: str,
    exif_country: str,
) -> str:
    """Joins all deduplicated geocoder address levels cleanly without city-size heuristics."""
    parts: list[str] = []
    seen: set[str] = set()
    for level in levels:
        label = level.label.strip()
        if label and label.casefold() not in seen:
            seen.add(label.casefold())
            parts.append(label)
    if parts:
        return ", ".join(parts)
    exif_parts = [part for part in (exif_city, exif_country) if part]
    return ", ".join(exif_parts)


def _wall_clock_key(item: ImmichAsset) -> tuple[bool, datetime, str]:
    """Returns a timezone-agnostic chronological sort key for same-day album assets."""
    if item.shot_at is None:
        return (True, datetime.max, item.asset_id)
    return (False, item.shot_at.replace(tzinfo=None), item.asset_id)


def _finalize_stop(cluster: list[tuple[ImmichAsset, float, float]]) -> DayRouteStop:
    """Aggregates one GPS cluster into an immutable `DayRouteStop`."""
    count = len(cluster)
    mean_lat = sum(lat for _, lat, _ in cluster) / count
    mean_lon = sum(lon for _, _, lon in cluster) / count
    times = [asset.shot_at for asset, _, _ in cluster if asset.shot_at is not None]
    exif_city = next((asset.exif_city for asset, _, _ in cluster if asset.exif_city), "")
    exif_country = next((asset.exif_country for asset, _, _ in cluster if asset.exif_country), "")
    return DayRouteStop(
        centroid_lat=mean_lat,
        centroid_lon=mean_lon,
        start_time=times[0] if times else None,
        end_time=times[-1] if times else None,
        photo_count=count,
        exif_city=exif_city,
        exif_country=exif_country,
    )


def _select_key_stops(stops: list[DayRouteStop]) -> list[DayRouteStop]:
    """Caps route stops to `_MAX_ROUTE_STOPS` by photo count while preserving chronological order."""
    if len(stops) <= _MAX_ROUTE_STOPS:
        return stops
    ranked_indices = sorted(range(len(stops)), key=lambda idx: (-stops[idx].photo_count, idx))
    keep_indices = sorted(ranked_indices[:_MAX_ROUTE_STOPS])
    return [stops[idx] for idx in keep_indices]


def cluster_day_stay_points(day_assets: tuple[ImmichAsset, ...]) -> list[DayRouteStop]:
    """Clusters all GPS assets of one chosen day into chronological stay-point stops (~500 m)."""
    same_day_gps: list[tuple[ImmichAsset, float, float]] = [
        (item, item.lat, item.lon)
        for item in day_assets
        if item.lat is not None and item.lon is not None
    ]
    if not same_day_gps:
        return []
    same_day_gps.sort(key=lambda entry: _wall_clock_key(entry[0]))

    stops: list[DayRouteStop] = []
    current: list[tuple[ImmichAsset, float, float]] = [same_day_gps[0]]
    sum_lat = same_day_gps[0][1]
    sum_lon = same_day_gps[0][2]

    for entry in same_day_gps[1:]:
        _, lat, lon = entry
        centroid_lat = sum_lat / len(current)
        centroid_lon = sum_lon / len(current)
        if haversine_meters(centroid_lat, centroid_lon, lat, lon) <= _STAY_POINT_RADIUS_M:
            current.append(entry)
            sum_lat += lat
            sum_lon += lon
        else:
            stops.append(_finalize_stop(current))
            current = [entry]
            sum_lat = lat
            sum_lon = lon

    stops.append(_finalize_stop(current))
    return _select_key_stops(stops)


def merge_adjacent_resolved_stops(resolved: list[ResolvedStop]) -> list[ResolvedStop]:
    """Merges consecutive stops that resolved to the same place label."""
    if not resolved:
        return []
    merged: list[ResolvedStop] = [resolved[0]]
    for item in resolved[1:]:
        prev = merged[-1]
        if prev.label.casefold() == item.label.casefold():
            merged[-1] = ResolvedStop(
                label=prev.label,
                start_time=prev.start_time if prev.start_time is not None else item.start_time,
                end_time=item.end_time if item.end_time is not None else prev.end_time,
                photo_count=prev.photo_count + item.photo_count,
            )
        else:
            merged.append(item)
    return merged



def build_slideshow_caption(
    selected: tuple[tuple[ImmichAsset, bytes], ...],
    place_label: str,
) -> str:
    """Builds a concise Russian date/time/place footer caption for a multi-photo slideshow."""
    parts: list[str] = []
    first_date = next((asset.shot_date for asset, _ in selected if asset.shot_date is not None), None)
    if first_date is not None:
        parts.append(first_date.strftime("%d.%m.%Y"))
    times = sorted(asset.shot_at for asset, _ in selected if asset.shot_at is not None)
    if times:
        start_s = times[0].strftime("%H:%M")
        end_s = times[-1].strftime("%H:%M")
        parts.append(start_s if start_s == end_s else f"{start_s}–{end_s}")
    if place_label:
        parts.append(place_label)
    return " · ".join(parts)


def format_resolved_stop(stop: ResolvedStop) -> str:
    """Formats one stop as `HH:MM-HH:MM: Place (N photos)` without raw coordinates."""
    time_part = ""
    if stop.start_time is not None and stop.end_time is not None:
        t1 = stop.start_time.strftime("%H:%M")
        t2 = stop.end_time.strftime("%H:%M")
        time_part = f"{t1}–{t2}" if t1 != t2 else t1
    elif stop.start_time is not None:
        time_part = stop.start_time.strftime("%H:%M")
    prefix = f"{time_part}: " if time_part else ""
    return f"{prefix}{stop.label} ({stop.photo_count} фото)"

def pick_random_day_group(
    assets: tuple[ImmichAsset, ...],
    *,
    excluded_days: frozenset[str],
) -> tuple[str | None, tuple[ImmichAsset, ...]]:
    """Groups album assets by calendar day and picks one day uniformly at random."""
    by_day: dict[str, list[ImmichAsset]] = {}
    undated: list[ImmichAsset] = []
    for item in assets:
        if item.shot_date is not None:
            by_day.setdefault(item.shot_date.isoformat(), []).append(item)
        else:
            undated.append(item)

    if by_day:
        eligible = [day_key for day_key in by_day if day_key not in excluded_days]
        pool = eligible if eligible else list(by_day.keys())
        chosen_day = pool[secrets.randbelow(len(pool))]
        return chosen_day, tuple(by_day[chosen_day])
    return None, tuple(undated)
