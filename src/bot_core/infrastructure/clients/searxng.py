"""Async SearXNG JSON search client for native Planner `search_web` tool calling.

Responsibility:
    Queries a self-hosted SearXNG instance (`/search?format=json`) and returns
    compact, sanitized search snippets (`title`, `url`, `snippet`) so the LLM
    can decide when and what to search natively without OpenWebUI legacy RAG
    pre-fetching full pages.

Invariants:
    - Zero `Any` annotations; strict Pydantic validation of response items.
    - Enforces bounded snippet length and result count to keep LLM context lean.
    - Raises `SearxngClientError` on network/HTTP/schema failures (fail-fast).

Dependencies:
    dataclasses, http, typing, httpx, pydantic, bot_core.domain.exceptions.

Extension Point:
    Add optional `fetch_url` page reader if full-article extraction is ever needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from bot_core.domain.exceptions import BotCoreError

_DEFAULT_TIMEOUT_SEC: Final[float] = 15.0
_DEFAULT_LIMIT: Final[int] = 5
_MAX_SNIPPET_CHARS: Final[int] = 400


class SearxngClientError(BotCoreError):
    """Raised when the SearXNG search endpoint fails or returns invalid JSON."""


class _RawSearxngResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    title: str = ""
    url: str = ""
    content: str = ""


class _RawSearxngResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    results: tuple[_RawSearxngResult, ...] = ()


@dataclass(frozen=True)
class SearchSnippet:
    """Compact search hit returned to the Planner `search_web` tool."""

    title: str
    url: str
    snippet: str


class SearxngClient:
    """Async client for self-hosted SearXNG JSON search."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        base_url: str,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self._http = http_client
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec

    async def search(
        self,
        query: str,
        *,
        limit: int = _DEFAULT_LIMIT,
    ) -> tuple[SearchSnippet, ...]:
        """Executes a SearXNG JSON search and returns up to `limit` compact snippets."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return ()

        url = f"{self._base_url}/search"
        params = {"q": cleaned_query, "format": "json"}
        try:
            response = await self._http.get(
                url,
                params=params,
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            msg = f"SearXNG request failed: {exc}"
            raise SearxngClientError(msg) from exc

        if response.status_code != HTTPStatus.OK:
            msg = f"SearXNG returned HTTP {response.status_code}: {response.text[:200]}"
            raise SearxngClientError(msg)

        try:
            parsed = _RawSearxngResponse.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            msg = f"Invalid SearXNG JSON response: {exc}"
            raise SearxngClientError(msg) from exc

        hits: list[SearchSnippet] = []
        for item in parsed.results:
            title = item.title.strip()
            link = item.url.strip()
            snippet = " ".join(item.content.split())[:_MAX_SNIPPET_CHARS]
            if not title and not snippet:
                continue
            hits.append(SearchSnippet(title=title, url=link, snippet=snippet))
            if len(hits) >= limit:
                break
        return tuple(hits)
