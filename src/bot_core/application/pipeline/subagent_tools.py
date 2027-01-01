"""Typed Pydantic output schemas and external tool factories for modifier subagents.

Responsibility:
    Defines the strict Pydantic v2 output contracts for the 4 thematic modifier
    subagents (`world_city`, `immich_memory`, `earth_science`, `history`) and
    provides pure factory functions that wrap `SearxngClient` and `OpenAlexClient`
    as `SubagentTool` instances with URL/DOI provenance tracking.

Invariants:
    - Zero module-level mutable dicts (`ToolSchema` dicts are created per call).
    - Every external search/paper lookup records verified URLs or DOIs in a
      caller-owned container so modifiers can reject hallucinated links/DOIs.
    - Zero `Any`, zero `object`.

Dependencies:
    datetime, typing, pydantic, bot_core.application.pipeline.subagent,
    bot_core.domain.formatting, bot_core.infrastructure.clients.*.

Extension Point:
    Add new subagent output schemas and tool wrappers here for future modifiers.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from bot_core.application.pipeline.subagent import SubagentTool
from bot_core.domain.formatting import JsonValue
from bot_core.infrastructure.clients.openalex import (
    OpenAlexClient,
    OpenAlexClientError,
    OpenAlexPaper,
    normalize_doi,
)
from bot_core.infrastructure.clients.searxng import SearxngClient, SearxngClientError

_DEFAULT_SEARCH_LIMIT: Final[int] = 8
_DEFAULT_OPENALEX_DAYS_BACK: Final[int] = 365
_MIN_OPENALEX_DAYS_BACK: Final[int] = 30
_MAX_OPENALEX_DAYS_BACK: Final[int] = 730
_DEFAULT_OPENALEX_LIMIT: Final[int] = 6


class WorldCitySubagentOutput(BaseModel):
    """Structured output returned by the `world_city` geography subagent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    russian_name: str = Field(min_length=1)
    region_ru: str = Field(min_length=1)
    brief_summary: str = Field(min_length=40)
    details_title: str = Field(min_length=3)
    details_paragraphs: tuple[str, ...] = Field(min_length=1, max_length=5)
    source_label: str = ""
    source_url: str = ""


class PhotoCaption(BaseModel):
    """Single explicitly indexed caption bound to a 1-based labeled image frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    photo_index: int = Field(ge=1, le=5)
    caption: str = Field(min_length=1)


class ImmichMemorySubagentOutput(BaseModel):
    """Structured output returned by the multimodal `immich_memory` subagent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_type: Literal["couple_or_shared", "solo_portrait", "place_without_people", "mixed"] = (
        Field(default="mixed")
    )
    place_title: str = Field(min_length=1)
    day_narrative_brief: str = Field(min_length=30)
    photo_captions: tuple[PhotoCaption, ...] = Field(min_length=1, max_length=5)
    notable_details: tuple[str, ...] = Field(min_length=1, max_length=5)


class EarthScienceSubagentOutput(BaseModel):
    """Structured output returned by the `earth_science` OpenAlex subagent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    paper_doi: str = Field(min_length=5)
    title_ru: str = Field(min_length=5)
    journal: str = Field(min_length=2)
    publication_date: str = Field(min_length=4)
    brief_summary: str = Field(min_length=40)
    details_title: str = Field(min_length=3)
    methods_paragraph: str = Field(min_length=20)
    results_paragraph: str = Field(min_length=20)
    conclusions_paragraph: str = Field(min_length=20)


class HistorySubagentOutput(BaseModel):
    """Structured output returned by the `history` calendar-day subagent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year: int = Field(ge=1, le=2100)
    event_key: str = Field(min_length=3, max_length=80)
    event_title_ru: str = Field(min_length=3)
    brief_summary: str = Field(min_length=30)
    details_title: str = Field(min_length=3)
    details_paragraphs: tuple[str, ...] = Field(min_length=1, max_length=4)
    source_label: str = ""
    source_url: str = ""


class MuseumObjectSubagentOutput(BaseModel):
    """Structured output returned by the multimodal `museum_object` curatorial subagent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title_ru: str = Field(min_length=2)
    brief_summary: str = Field(min_length=40)
    details_title: str = Field(min_length=3)
    details_paragraphs: tuple[str, ...] = Field(min_length=2, max_length=4)
    selected_photo_indices: tuple[int, ...] = Field(min_length=1, max_length=4)
    photo_captions: tuple[PhotoCaption, ...] = Field(min_length=1, max_length=4)
    source_label: str = ""
    source_url: str = ""


def make_searxng_search_tool(
    searxng: SearxngClient,
    *,
    verified_urls: set[str],
    max_calls: int = 8,
) -> SubagentTool:
    """Creates a bounded `search_web` subagent tool that records all retrieved URLs."""
    call_counter: list[int] = [0]

    async def _handler(arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if call_counter[0] >= max_calls:
            return {"error": f"Search limit ({max_calls}) reached; call submit_result now."}
        raw_query = arguments.get("query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        if not query:
            return {"error": "query must be a non-empty string"}
        call_counter[0] += 1
        try:
            hits = await searxng.search(query, limit=_DEFAULT_SEARCH_LIMIT)
        except SearxngClientError as exc:
            return {"error": f"search_web failed: {exc}"}
        results: list[JsonValue] = []
        for hit in hits:
            if hit.url.startswith(("http://", "https://")):
                verified_urls.add(hit.url)
            results.append({"title": hit.title, "url": hit.url, "snippet": hit.snippet})
        return {"results": results}

    return SubagentTool(
        name="search_web",
        schema={
            "type": "function",
            "function": {
                "name": "search_web",
                "description": (
                    "Search the web for verified encyclopedic, geographical, or historical "
                    "facts. Returns titles, verified URLs, and concise snippets."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise, specific search query.",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        handler=_handler,
    )


def _paper_to_json(paper: OpenAlexPaper) -> dict[str, JsonValue]:
    return {
        "doi": paper.doi,
        "doi_url": paper.doi_url,
        "title": paper.title,
        "journal": paper.journal,
        "publication_date": paper.publication_date,
        "cited_by_count": paper.cited_by_count,
        "authors": list(paper.authors),
        "abstract": paper.abstract,
        "oa_url": paper.oa_url,
    }


def make_openalex_tools(
    openalex: OpenAlexClient,
    *,
    reference_today: date,
    excluded_dois: frozenset[str],
    seen_papers: dict[str, OpenAlexPaper],
    max_search_calls: int = 6,
) -> tuple[SubagentTool, SubagentTool]:
    """Creates `search_papers` and `get_paper` subagent tools with strict DOI tracking."""
    search_counter: list[int] = [0]
    normalized_excluded = frozenset(normalize_doi(item).casefold() for item in excluded_dois)

    async def _search_handler(arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if search_counter[0] >= max_search_calls:
            return {"error": f"Paper search limit ({max_search_calls}) reached; call submit_result."}
        raw_query = arguments.get("query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        if not query:
            return {"error": "query must be a non-empty string"}
        raw_days = arguments.get("days_back")
        days_back = _DEFAULT_OPENALEX_DAYS_BACK
        if isinstance(raw_days, int) and not isinstance(raw_days, bool):
            days_back = max(_MIN_OPENALEX_DAYS_BACK, min(raw_days, _MAX_OPENALEX_DAYS_BACK))
        from_date = reference_today - timedelta(days=days_back)
        search_counter[0] += 1
        try:
            papers = await openalex.search_papers(
                query,
                from_publication_date=from_date,
                limit=_DEFAULT_OPENALEX_LIMIT,
            )
        except OpenAlexClientError as exc:
            return {"error": f"OpenAlex search failed: {exc}"}

        filtered: list[JsonValue] = []
        for paper in papers:
            if paper.doi.casefold() in normalized_excluded:
                continue
            seen_papers[paper.doi.casefold()] = paper
            filtered.append(_paper_to_json(paper))
        return {"papers": filtered}

    async def _get_handler(arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        raw_doi = arguments.get("doi")
        doi = raw_doi.strip() if isinstance(raw_doi, str) else ""
        if not doi:
            return {"error": "doi must be a non-empty string"}
        try:
            paper = await openalex.fetch_paper_by_doi(doi)
        except OpenAlexClientError as exc:
            return {"error": f"OpenAlex paper fetch failed: {exc}"}
        seen_papers[paper.doi.casefold()] = paper
        return {"paper": _paper_to_json(paper)}

    search_tool = SubagentTool(
        name="search_papers",
        schema={
            "type": "function",
            "function": {
                "name": "search_papers",
                "description": (
                    "Search OpenAlex for recent peer-reviewed scientific journal articles "
                    "with verified DOIs and abstracts."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "English scientific search query.",
                        },
                        "days_back": {
                            "type": "integer",
                            "description": "Recency window in days (30 to 730, default 365).",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        handler=_search_handler,
    )
    get_tool = SubagentTool(
        name="get_paper",
        schema={
            "type": "function",
            "function": {
                "name": "get_paper",
                "description": "Fetch full OpenAlex metadata and abstract for one paper by DOI.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doi": {
                            "type": "string",
                            "description": "Canonical DOI string (e.g. 10.xxxx/...).",
                        },
                    },
                    "required": ["doi"],
                },
            },
        },
        handler=_get_handler,
    )
    return search_tool, get_tool
