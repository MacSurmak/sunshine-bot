"""Foundational deterministic DAG modifiers: saved places, notes, and weather telemetry.

Responsibility:
    Implements `SavedPlacesModifier`, `NotesModifier`, and `WeatherModifier`
    on top of `ArtifactBus`.

Invariants:
    - Strictly implements `ModifierAdapter[PipelineContext]` with zero hidden flags.
    - All DB access runs inside short-lived `async with ctx.session_factory()` blocks.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    collections.abc, datetime, typing, bot_core.application.city_telemetry,
    bot_core.application.pipeline.*, bot_core.domain.*, bot_core.infrastructure.*.

Extension Point:
    Add new lightweight deterministic core modifiers here.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.city_telemetry import collect_unified_weather_context
from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    GEO_TARGETS,
    WEATHER_REPORTS,
    ComposerBrief,
    GeoTarget,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.domain.formatting import WEEKDAYS_RU, format_russian_date
from bot_core.domain.sunshine import ContextNote
from bot_core.infrastructure.clients.geo import GeoTelemetryClient
from bot_core.infrastructure.clients.modifiers import ClimateAnomalyClient
from bot_core.infrastructure.clients.openweather import OpenWeatherClient
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository

_PRIORITY_WEATHER: Final[int] = 10
_PRIORITY_NOTES: Final[int] = 90


_NOTES_GUIDANCE: Final[str] = (
    "Это напоминания о делах и планах для девушки (или общих планах пары, если это "
    "следует из смысла заметки) — мягко, тепло и естественно напомни ей о них с "
    "точными датами, не переписывая заметки как свои собственные задачи и не оформляя сухим списком."
)

_WEATHER_GUIDANCE: Final[str] = (
    "Указания по погоде: автор находится в том же текущем городе, что и адресат — говори "
    "о текущем месте изнутри, а советы по одежде давай строго для текущего "
    "местонахождения; отслеживаемые города вынеси отдельным коротким абзацем как контраст "
    "без советов по одежде; погоду дополнительных мест из сводок вплетай внутрь их "
    "смысловых абзацев; климатическую норму, отклонение, воздух, давление, ветер, "
    "влажность, световой день и магнитосферу упоминай только когда они примечательны или "
    "влияют на комфорт; ноль градусов пиши без знака плюс."
)


def _format_notes_brief(notes: list[ContextNote]) -> str:
    """Formats active admin context notes into a clean Russian prompt block."""
    lines: list[str] = []
    for note in notes:
        when_parts: list[str] = []
        if note.event_date is not None:
            when_parts.append(
                f"{format_russian_date(note.event_date)} ({WEEKDAYS_RU[note.event_date.weekday()]})"
            )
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

    @property
    def auto_provide(self) -> bool:
        return True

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

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        async with ctx.session_factory() as session:
            repo = SunshineRepository(session)
            notes = await repo.list_relevant_notes(
                ref_date=ctx.local_today,
                horizon_days=2,
                now_local_time=ctx.reference_local_dt.time(),
            )
        if not notes:
            return
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading="Активные заметки и напоминания",
                body=f"{_NOTES_GUIDANCE}\n\n{_format_notes_brief(notes)}",
                summary_label=f"заметки ({len(notes)})",
                priority=_PRIORITY_NOTES,
            ),
        )


class WeatherModifier:
    """Consumes `GEO_TARGETS` and publishes equal weather telemetry into `COMPOSER_BRIEFS`."""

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
        return (WEATHER_REPORTS, COMPOSER_BRIEFS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (GEO_TARGETS,)

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        targets = ctx.bus.get(GEO_TARGETS)
        if not targets:
            return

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
            dedup_labels = ", ".join(city.report.label for city in weather_ctx.all_cities)
            await ctx.report_progress(f"Телеметрия ({total_cities}): {dedup_labels}")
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
                    body=_WEATHER_GUIDANCE + "\n" + "\n".join(prompt_lines),
                    summary_label=f"{self.title_ru} ({total_cities})",
                    priority=_PRIORITY_WEATHER,
                ),
            )
