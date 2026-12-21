"""Foundational deterministic DAG modifiers: saved places, notes, and weather telemetry.

Responsibility:
    Implements the core data-producing and telemetry-enriching `ModifierAdapter`
    plugins:
    - `SavedPlacesModifier` (`saved_places`): loads DB `saved_places` -> `GEO_TARGETS`.
    - `NotesModifier` (`notes`): loads active DB `ContextNote` reminders -> `COMPOSER_BRIEFS`.
    - `WeatherModifier` (`weather_today` / `weather_tomorrow`): consumes `GEO_TARGETS`,
      collects equal weather + AQI + daylight + 30-year ERA5 climate norm + Kp ->
      `WEATHER_REPORTS`, `COMPOSER_BRIEFS`, and `RICH_SECTIONS` (`weather_table`).

Invariants:
    - Strictly implements `ModifierAdapter[PipelineContext]` with zero hidden flags.
    - All DB access runs inside short-lived `async with ctx.session_factory()` blocks.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    typing, bot_core.application.city_telemetry, bot_core.application.pipeline.*,
    bot_core.domain.formatting, bot_core.domain.sunshine,
    bot_core.infrastructure.clients.*, bot_core.infrastructure.db.repos.sunshine_repo.

Extension Point:
    Add new deterministic core modifiers (e.g. calendar events) in this module.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.city_telemetry import collect_unified_weather_context
from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    RICH_SECTIONS,
    WEATHER_REPORTS,
    ComposerBrief,
    GeoTarget,
    RichSection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.rich_builder import build_weather_table_block
from bot_core.domain.formatting import WEEKDAYS_RU, format_russian_date
from bot_core.domain.sunshine import ContextNote
from bot_core.infrastructure.clients.geo import GeoTelemetryClient
from bot_core.infrastructure.clients.modifiers import ClimateAnomalyClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository

_PRIORITY_WEATHER: Final[int] = 10
_PRIORITY_NOTES: Final[int] = 90


def _format_notes_brief(notes: list[ContextNote]) -> str:
    """Formats active admin context notes into a clean Russian prompt block."""
    lines: list[str] = []
    for note in notes:
        when_parts: list[str] = []
        if note.event_date is not None:
            when_parts.append(f"{format_russian_date(note.event_date)} ({WEEKDAYS_RU[note.event_date.weekday()]})")
        if note.event_time is not None:
            when_parts.append(note.event_time.strftime("%H:%M"))
        when_label = f" ({', '.join(when_parts)})" if when_parts else ""
        lines.append(f"- {note.summary}{when_label}")
    return "\n".join(lines)


class SavedPlacesModifier:
    """Loads DB-backed `saved_places` and publishes them into `GEO_TARGETS`."""

    @property
    def id(self) -> str:
        return "saved_places"

    @property
    def title_ru(self) -> str:
        return "Мои города"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS,)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        async with ctx.session_factory() as session:
            repo = SunshineRepository(session)
            places = await repo.list_places()
        for place in places:
            ctx.bus.publish(
                GEO_TARGETS,
                GeoTarget(
                    label=place.name,
                    lat=place.lat,
                    lon=place.lon,
                    query_city=place.query_city,
                    role="current" if place.is_current else "saved",
                    source_modifier=self.id,
                ),
            )


class NotesModifier:
    """Loads active upcoming reminders from PostgreSQL and publishes a `ComposerBrief`."""

    @property
    def id(self) -> str:
        return "notes"

    @property
    def title_ru(self) -> str:
        return "Заметки"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS,)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    async def run(self, ctx: PipelineContext) -> None:
        async with ctx.session_factory() as session:
            repo = SunshineRepository(session)
            notes = await repo.list_relevant_notes(ref_date=ctx.local_today, horizon_days=2)
        if not notes:
            return
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Активные заметки и напоминания (мягко вплети в текст с точными датами)",
                body=_format_notes_brief(notes),
                summary_label=f"заметки ({len(notes)})",
                priority=_PRIORITY_NOTES,
            ),
        )


class WeatherModifier:
    """Consumes `GEO_TARGETS` and publishes equal weather telemetry plus a Rich Table."""

    def __init__(
        self,
        *,
        forecast_tomorrow: bool,
        weather_client: OpenWeatherClient,
        geo_client: GeoTelemetryClient | None = None,
        climate_client: ClimateAnomalyClient | None = None,
    ) -> None:
        self._forecast_tomorrow = forecast_tomorrow
        self._weather = weather_client
        self._geo = geo_client
        self._climate = climate_client

    @property
    def id(self) -> str:
        return "weather_tomorrow" if self._forecast_tomorrow else "weather_today"

    @property
    def title_ru(self) -> str:
        return "Погода на завтра" if self._forecast_tomorrow else "Погода сегодня"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (WEATHER_REPORTS, COMPOSER_BRIEFS, RICH_SECTIONS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS,)

    async def run(self, ctx: PipelineContext) -> None:
        targets = ctx.bus.get(GEO_TARGETS)
        if not targets:
            return

        labels = ", ".join(target.label for target in targets)
        await ctx.report_progress(f"Телеметрия ({len(targets)}): {labels}")

        weather_ctx = await collect_unified_weather_context(
            targets=targets,
            forecast_tomorrow=self._forecast_tomorrow,
            local_today=ctx.local_today,
            weather_client=self._weather,
            geo_client=self._geo,
            climate_client=self._climate,
        )
        climate_ok, total_cities, detail = weather_ctx.describe_for_trace()
        if total_cities > 0:
            await ctx.report_progress(f"Клим. норма ({climate_ok}/{total_cities}): {detail}")

        reports = tuple(city.report for city in weather_ctx.all_cities)
        for report in reports:
            ctx.bus.publish(WEATHER_REPORTS, report)

        prompt_lines = weather_ctx.format_prompt_lines()
        if prompt_lines:
            horizon = "Прогноз погоды на завтра" if self._forecast_tomorrow else "Погода на сегодня"
            ctx.bus.publish(
                COMPOSER_BRIEFS,
                ComposerBrief(
                    modifier_id=self.id,
                    heading=horizon,
                    body="\n".join(prompt_lines),
                    summary_label=f"{self.title_ru} ({total_cities})",
                    priority=_PRIORITY_WEATHER,
                ),
            )

        if reports:
            table_caption = (
                "Прогноз на завтра и отклонение от 30-летней нормы"
                if self._forecast_tomorrow
                else "Погода сейчас и отклонение от 30-летней нормы"
            )
            table_block = build_weather_table_block(reports, caption=table_caption)
            ctx.bus.publish(
                RICH_SECTIONS,
                RichSection(
                    section_id="weather_table",
                    title="Компактная таблица погоды и климатической нормы по городам",
                    blocks=(table_block,),
                ),
            )
