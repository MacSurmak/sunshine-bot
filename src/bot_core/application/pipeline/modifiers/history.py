"""This-day-in-history DAG modifier (`this_day_in_history`).

Responsibility:
    Runs `subagent_history` with SearXNG web search and URL verification to
    publish a curated historical fact card, composer brief, and history tag.

Invariants:
    - Never publishes an unverified external URL.
    - Strictly stateless; topic anti-repeat comes from `ctx.history`.

Dependencies:
    typing, bot_core.application.pipeline.*, bot_core.domain.formatting,
    bot_core.infrastructure.clients.searxng.

Extension Point:
    Add domain filters or cultural-calendar sources here.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.pipeline.artifacts import (
    COMPOSER_BRIEFS,
    HISTORY_TAGS,
    RICH_SECTIONS,
    ComposerBrief,
    HistoryTag,
    RichSection,
)
from bot_core.application.pipeline.bus import ArtifactKey, ArtifactPayload
from bot_core.application.pipeline.context import PipelineContext
from bot_core.application.pipeline.modifiers.earth_news import verified_footer_link
from bot_core.application.pipeline.rich_builder import build_details_block
from bot_core.application.pipeline.subagent import SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    HistorySubagentOutput,
    make_searxng_search_tool,
)
from bot_core.domain.formatting import MONTHS_GENITIVE_RU
from bot_core.infrastructure.clients.searxng import SearxngClient

_RECENT_HISTORY_WINDOW: Final[int] = 20

class ThisDayInHistoryModifier:
    """Researches one verified calendar-day historical event via subagent and emits details."""

    def __init__(self, *, searxng_client: SearxngClient | None = None) -> None:
        self._searxng = searxng_client

    @property
    def id(self) -> str:
        return "this_day_in_history"

    @property
    def title_ru(self) -> str:
        return "День в истории"

    @property
    def produces(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return (COMPOSER_BRIEFS, RICH_SECTIONS, HISTORY_TAGS)

    @property
    def consumes(self) -> tuple[ArtifactKey[ArtifactPayload], ...]:
        return ()

    @property
    def auto_provide(self) -> bool:
        return False

    async def run(self, ctx: PipelineContext) -> None:
        month_ru = MONTHS_GENITIVE_RU[ctx.local_today.month - 1]
        day_label = f"{ctx.local_today.day} {month_ru}"
        excluded = ctx.history.values_for(
            "history_event_key", limit=_RECENT_HISTORY_WINDOW
        )

        verified_urls: set[str] = set()
        tools = (
            (make_searxng_search_tool(self._searxng, verified_urls=verified_urls, max_calls=6),)
            if self._searxng is not None
            else ()
        )
        spec = SubagentSpec(
            name="history",
            prompt_name="subagent_history",
            output_schema=HistorySubagentOutput,
            tools=tools,
            max_steps=10,
        )
        excluded_line = (
            "Исключить уже показанные события: " + ", ".join(sorted(excluded)[:10])
            if excluded
            else "Список исключений пуст."
        )
        user_prompt = (
            f"Календарная дата: строго {day_label}.\n"
            f"{excluded_line}\n"
            "Найди одно достоверное событие строго на эту дату и вызови `submit_result`."
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=user_prompt,
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        event_key = result.event_key.strip().lower()
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=result.details_paragraphs,
            footer_link=verified_footer_link(
                label=result.source_label,
                url=result.source_url,
                verified_urls=verified_urls,
            ),
            is_open=False,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Историческая справка ({result.year}): {result.event_title_ru}",
                blocks=(details_block,),
            ),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="history_event_key", value=event_key),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Историческая дата ({day_label}, {result.year}): {result.event_title_ru}",
                body=result.brief_summary,
                summary_label=f"день в истории: {day_label} ({result.year})",
                priority=60,
            ),
        )
