"""Async OpenAlex academic literature client for verified Earth-science digests.

Responsibility:
    Queries the public OpenAlex REST API (`/works`) to search peer-reviewed
    scientific journal articles with verified DOIs and reconstructs their
    abstracts from OpenAlex inverted-index payloads.

Invariants:
    - Strictly filters to peer-reviewed journal articles (`type:article`) that
      have a valid DOI (`has_doi:true`).
    - Normalizes every DOI into canonical `10.xxxx/...` form and `https://doi.org/...` URL.
    - Zero `Any`, zero `object`, zero silent fallbacks; raises `OpenAlexClientError`
      on network, HTTP, or schema validation failures.

Dependencies:
    dataclasses, datetime, http, typing, httpx, pydantic, bot_core.domain.exceptions.

Extension Point:
    Extend `OpenAlexPaper` with additional bibliographic metadata (e.g. OA PDF URL,
    topics) without changing modifier tool contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from http import HTTPStatus
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from bot_core.domain.exceptions import BotCoreError

_OPENALEX_API_BASE: Final[str] = "https://api.openalex.org"
_DEFAULT_TIMEOUT_SEC: Final[float] = 15.0
_DEFAULT_LIMIT: Final[int] = 8
_MAX_ABSTRACT_CHARS: Final[int] = 2400
_DOI_PREFIX_HTTPS: Final[str] = "https://doi.org/"
_DOI_PREFIX_HTTP: Final[str] = "http://doi.org/"
_USER_AGENT: Final[str] = "sunshine-bot/3.0 (https://github.com/MacSurmak/sunshine-bot)"


class OpenAlexClientError(BotCoreError):
    """Raised when the OpenAlex API request fails or returns an invalid payload."""


class _RawSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    display_name: str = ""


class _RawPrimaryLocation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    source: _RawSource | None = None
    landing_page_url: str | None = None


class _RawAuthor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    display_name: str = ""


class _RawAuthorship(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    author: _RawAuthor | None = None


class _RawOpenAccess(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    oa_url: str | None = None


class _RawWork(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = ""
    doi: str | None = None
    title: str | None = None
    publication_date: str | None = None
    cited_by_count: int = 0
    primary_location: _RawPrimaryLocation | None = None
    authorships: tuple[_RawAuthorship, ...] = ()
    open_access: _RawOpenAccess | None = None
    abstract_inverted_index: dict[str, list[int]] | None = None


class _RawSearchResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    results: tuple[_RawWork, ...] = ()


@dataclass(frozen=True)
class OpenAlexPaper:
    """Verified peer-reviewed paper record returned by OpenAlex."""

    openalex_id: str
    doi: str
    doi_url: str
    title: str
    journal: str
    publication_date: str
    cited_by_count: int
    authors: tuple[str, ...]
    abstract: str
    oa_url: str


def normalize_doi(raw_doi: str) -> str:
    """Strips URL prefixes from a DOI and returns canonical `10.xxxx/...` form."""
    cleaned = raw_doi.strip().rstrip(".,;)")
    lower = cleaned.lower()
    if lower.startswith(_DOI_PREFIX_HTTPS):
        return cleaned[len(_DOI_PREFIX_HTTPS) :].strip()
    if lower.startswith(_DOI_PREFIX_HTTP):
        return cleaned[len(_DOI_PREFIX_HTTP) :].strip()
    if lower.startswith("doi:"):
        return cleaned[4:].strip()
    return cleaned


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstructs plain-text abstract from an OpenAlex inverted index."""
    if not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = [
        (pos, token)
        for token, positions in inverted_index.items()
        for pos in positions
    ]
    if not positioned:
        return ""
    positioned.sort(key=lambda item: item[0])
    text = " ".join(token for _, token in positioned)
    return " ".join(text.split())[:_MAX_ABSTRACT_CHARS]


def _parse_work(raw: _RawWork) -> OpenAlexPaper | None:
    """Converts a validated OpenAlex work record into `OpenAlexPaper` if it has a DOI and title."""
    if not raw.doi or not raw.title:
        return None
    doi = normalize_doi(raw.doi)
    if not doi.startswith("10."):
        return None
    journal = ""
    if raw.primary_location is not None and raw.primary_location.source is not None:
        journal = raw.primary_location.source.display_name.strip()
    authors = tuple(
        auth.author.display_name.strip()
        for auth in raw.authorships[:5]
        if auth.author is not None and auth.author.display_name.strip()
    )
    oa_url = ""
    if raw.open_access is not None and raw.open_access.oa_url:
        oa_url = raw.open_access.oa_url.strip()
    elif raw.primary_location is not None and raw.primary_location.landing_page_url:
        oa_url = raw.primary_location.landing_page_url.strip()

    return OpenAlexPaper(
        openalex_id=raw.id.strip(),
        doi=doi,
        doi_url=f"{_DOI_PREFIX_HTTPS}{doi}",
        title=" ".join(raw.title.split()),
        journal=journal,
        publication_date=raw.publication_date.strip() if raw.publication_date is not None else "",
        cited_by_count=raw.cited_by_count,
        authors=authors,
        abstract=reconstruct_abstract(raw.abstract_inverted_index),
        oa_url=oa_url,
    )


class OpenAlexClient:
    """Async REST client for OpenAlex peer-reviewed Earth-science literature."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        base_url: str = _OPENALEX_API_BASE,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self._http = http_client
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec

    async def search_papers(
        self,
        query: str,
        *,
        from_publication_date: date,
        limit: int = _DEFAULT_LIMIT,
    ) -> tuple[OpenAlexPaper, ...]:
        """Searches OpenAlex for peer-reviewed journal articles with DOIs and abstracts."""
        cleaned = query.strip()
        if not cleaned:
            return ()

        url = f"{self._base_url}/works"
        filter_expr = (
            f"type:article,has_doi:true,has_abstract:true,"
            f"from_publication_date:{from_publication_date.isoformat()}"
        )
        params = {
            "search": cleaned,
            "filter": filter_expr,
            "sort": "relevance_score:desc",
            "per-page": str(max(1, min(limit, 20))),
        }
        try:
            response = await self._http.get(
                url,
                params=params,
                headers={"User-Agent": _USER_AGENT},
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            msg = f"OpenAlex search failed: {exc}"
            raise OpenAlexClientError(msg) from exc

        if response.status_code != HTTPStatus.OK:
            msg = f"OpenAlex search returned HTTP {response.status_code}: {response.text[:200]}"
            raise OpenAlexClientError(msg)

        try:
            parsed = _RawSearchResponse.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            msg = f"Invalid OpenAlex search JSON: {exc}"
            raise OpenAlexClientError(msg) from exc

        papers: list[OpenAlexPaper] = []
        for raw in parsed.results:
            paper = _parse_work(raw)
            if paper is not None:
                papers.append(paper)
            if len(papers) >= limit:
                break
        return tuple(papers)

    async def fetch_paper_by_doi(self, raw_doi: str) -> OpenAlexPaper:
        """Fetches a single verified OpenAlex paper record by its DOI."""
        doi = normalize_doi(raw_doi)
        if not doi.startswith("10."):
            msg = f"Invalid DOI format: '{raw_doi}'"
            raise OpenAlexClientError(msg)

        url = f"{self._base_url}/works/{_DOI_PREFIX_HTTPS}{doi}"
        try:
            response = await self._http.get(
                url,
                headers={"User-Agent": _USER_AGENT},
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            msg = f"OpenAlex paper fetch failed for '{doi}': {exc}"
            raise OpenAlexClientError(msg) from exc

        if response.status_code != HTTPStatus.OK:
            msg = f"OpenAlex paper fetch returned HTTP {response.status_code} for '{doi}'"
            raise OpenAlexClientError(msg)

        try:
            raw = _RawWork.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            msg = f"Invalid OpenAlex work JSON for '{doi}': {exc}"
            raise OpenAlexClientError(msg) from exc

        paper = _parse_work(raw)
        if paper is None:
            msg = f"OpenAlex work '{doi}' is missing required DOI or title"
            raise OpenAlexClientError(msg)
        return paper
