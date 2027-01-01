"""Modular DAG modifier plugins package.

Responsibility:
    Re-exports all core and thematic `ModifierAdapter` implementations plus
    route/nickname helper functions so callers import from a single clean package.

Invariants:
    - One focused module per modifier domain; zero god-modules.

Dependencies:
    bot_core.application.pipeline.modifiers.*.

Extension Point:
    Add new modifier modules inside `pipeline/modifiers/` and re-export them here.
"""

from __future__ import annotations

from bot_core.application.pipeline.modifiers.core import (
    NotesModifier,
    WeatherModifier,
)
from bot_core.application.pipeline.modifiers.earth_news import EarthNewsModifier
from bot_core.application.pipeline.modifiers.history import ThisDayInHistoryModifier
from bot_core.application.pipeline.modifiers.immich_memory import ImmichMemoryModifier
from bot_core.application.pipeline.modifiers.immich_route import (
    DayRouteStop,
    cluster_day_stay_points,
    format_place_from_levels,
)
from bot_core.application.pipeline.modifiers.museum_object import MuseumObjectModifier
from bot_core.application.pipeline.modifiers.nickname import (
    FavoriteWordCandidate,
    NicknameModifier,
    build_sampler_state,
    pick_weighted_favorite,
)
from bot_core.application.pipeline.modifiers.world_city import WorldCityModifier

__all__ = [
    "DayRouteStop",
    "EarthNewsModifier",
    "FavoriteWordCandidate",
    "ImmichMemoryModifier",
    "MuseumObjectModifier",
    "NicknameModifier",
    "NotesModifier",
    "ThisDayInHistoryModifier",
    "WeatherModifier",
    "WorldCityModifier",
    "build_sampler_state",
    "cluster_day_stay_points",
    "format_place_from_levels",
    "pick_weighted_favorite",
]
