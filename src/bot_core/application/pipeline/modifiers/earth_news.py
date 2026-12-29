"""OpenAlex Earth-science research DAG modifier (`earth_news`).

Responsibility:
    Runs `subagent_earth_science` with OpenAlex paper search/fetch tools and
    strict DOI verification to publish a structured science details card,
    composer brief, and history tag.

Invariants:
    - Never publishes an unverified DOI or hallucinated external URL.
    - Strictly stateless; DOI anti-repeat comes from `ctx.history`.

Dependencies:
    typing, bot_core.application.pipeline.*, bot_core.infrastructure.clients.openalex.

Extension Point:
    Extend with additional curated scientific domains or open-access sources.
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
from bot_core.application.pipeline.rich_builder import build_details_block
from bot_core.application.pipeline.subagent import SubagentError, SubagentSpec
from bot_core.application.pipeline.subagent_tools import (
    EarthScienceSubagentOutput,
    make_openalex_tools,
)
from bot_core.domain.formatting import MONTHS_GENITIVE_RU
from bot_core.infrastructure.clients.openalex import (
    OpenAlexClient,
    OpenAlexPaper,
    normalize_doi,
)

_RECENT_DOIS_WINDOW: Final[int] = 20

def verified_footer_link(
    *,
    label: str,
    url: str,
    verified_urls: set[str],
) -> tuple[str, str] | None:
    """Returns `(label, url)` only if `url` was verbatim returned by an external tool."""
    clean_url = url.strip()
    if clean_url and clean_url in verified_urls:
        clean_label = label.strip() if label.strip() else clean_url
        return (clean_label, clean_url)
    return None

class EarthNewsModifier:
    """Researches one peer-reviewed Earth-science paper via OpenAlex subagent with DOI verification."""

    def __init__(self, *, openalex_client: OpenAlexClient) -> None:
        self._openalex = openalex_client

    @property
    def id(self) -> str:
        return "earth_news"

    @property
    def title_ru(self) -> str:
        return "Наука о Земле"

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
        excluded_dois = ctx.history.values_for(
            "earth_science_doi", limit=_RECENT_DOIS_WINDOW
        )
        seen_papers: dict[str, OpenAlexPaper] = {}
        search_tool, get_tool = make_openalex_tools(
            self._openalex,
            reference_today=ctx.local_today,
            excluded_dois=excluded_dois,
            seen_papers=seen_papers,
            max_search_calls=6,
        )
        spec = SubagentSpec(
            name="earth_science",
            prompt_name="subagent_earth_science",
            output_schema=EarthScienceSubagentOutput,
            tools=(search_tool, get_tool),
            max_steps=10,
        )
        month_ru = MONTHS_GENITIVE_RU[ctx.local_today.month - 1]
        excluded_line = (
            "Недавно использованные DOI (исключить): " + ", ".join(sorted(excluded_dois)[:10])
            if excluded_dois
            else "Список исключений пуст."
        )
        user_prompt = (
            f"Текущая дата: {ctx.local_today.day} {month_ru} {ctx.local_today.year}.\n"
            f"{excluded_line}\n"
            "Найди одну сильную рецензируемую научную статью через OpenAlex и вызови `submit_result`."
        )
        result = await ctx.subagent.run(
            spec,
            user_prompt=user_prompt,
            on_step=ctx.on_progress,
            on_llm_call=ctx.on_llm_call,
        )

        norm_doi = normalize_doi(result.paper_doi)
        verified_paper = seen_papers.get(norm_doi.casefold())
        if verified_paper is None:
            msg = f"earth_science subagent submitted unverified DOI '{result.paper_doi}'"
            raise SubagentError(msg)

        journal_label = verified_paper.journal if verified_paper.journal else result.journal
        footer_label = (
            f"{journal_label} · DOI: {verified_paper.doi}"
            if journal_label
            else f"DOI: {verified_paper.doi}"
        )
        details_block = build_details_block(
            summary=result.details_title,
            paragraphs=(
                f"<b>Методы:</b> {result.methods_paragraph}",
                f"<b>Результаты:</b> {result.results_paragraph}",
                f"<b>Выводы:</b> {result.conclusions_paragraph}",
            ),
            footer_link=(footer_label, verified_paper.doi_url),
            is_open=False,
        )
        ctx.bus.publish(
            RICH_SECTIONS,
            RichSection(
                section_id=self.id,
                title=f"Научная статья: {result.title_ru}",
                blocks=(details_block,),
            ),
        )
        ctx.bus.publish(
            HISTORY_TAGS,
            HistoryTag(modifier_id=self.id, key="earth_science_doi", value=verified_paper.doi),
        )
        ctx.bus.publish(
            COMPOSER_BRIEFS,
            ComposerBrief(
                modifier_id=self.id,
                heading=f"Свежее научное исследование: {result.title_ru}",
                body=(
                    f"Журнал: {journal_label} ({result.publication_date}).\n"
                    f"{result.brief_summary}\n"
                    "Подробные методы, цифры и ссылка на оригинал раскроются в сворачиваемом блоке."
                ),
                summary_label=f"наука о Земле (DOI {verified_paper.doi})",
                priority=50,
            ),
        )
