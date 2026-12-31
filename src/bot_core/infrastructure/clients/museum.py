"""Open-access museum collection client (The Met + Art Institute of Chicago).

Responsibility:
    Discovers public-domain museum artifacts with verified high-resolution photography
    (including additional real angles for swipeable carousels, strictly without
    artificial cropping) and downloads Telegram-safe JPEG bytes.

Invariants:
    - Reuses `get_with_transient_retry` from `clients/_http.py` (no duplicate retry loops).
    - Never fabricates metadata or image URLs; strictly validates JSON payload types.
    - Never crops museum photos; only downscales oversized images proportionally to fit
      Telegram limits while preserving the full artifact composition.
    - Zero `Any`, zero `object`, zero silent `except Exception`.

Dependencies:
    asyncio, io, secrets, collections.abc, dataclasses, typing, httpx, loguru, PIL,
    bot_core.domain.exceptions, bot_core.infrastructure.clients._http.

Extension Point:
    Add new open-access museum providers (e.g. Rijksmuseum, Europeana) alongside
    `_pick_from_met` and `_pick_from_aic`.
"""

from __future__ import annotations

import asyncio
import io
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import httpx
from loguru import logger
from PIL import Image, UnidentifiedImageError

from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue
from bot_core.infrastructure.clients._http import get_with_transient_retry

_MET_BASE_URL: Final[str] = "https://collectionapi.metmuseum.org/public/collection/v1"
_AIC_BASE_URL: Final[str] = "https://api.artic.edu/api/v1"
_AIC_DEFAULT_IIIF: Final[str] = "https://www.artic.edu/iiif/2"
_DEFAULT_TIMEOUT_SEC: Final[float] = 15.0
_IMAGE_TIMEOUT_SEC: Final[float] = 20.0
_MAX_ATTEMPTS: Final[int] = 2
_RETRY_DELAY_SEC: Final[float] = 1.0
_MIN_CAROUSEL_IMAGES: Final[int] = 2
_MAX_CAROUSEL_IMAGES: Final[int] = 4
_MAX_CANDIDATE_PROBES: Final[int] = 8
_MIN_IMAGE_EDGE_PX: Final[int] = 64
_MAX_IMAGE_EDGE_PX: Final[int] = 2048
_MAX_IMAGE_BYTES: Final[int] = 4 * 1024 * 1024
_JPEG_QUALITY: Final[int] = 88
_HTTP_OK: Final[int] = 200

_CURATED_TOPICS: Final[tuple[str, ...]] = (
    "porcelain floral",
    "folk ornament",
    "botanical print",
    "embroidered textile",
    "painted ceramic",
    "book illustration",
    "miniature toy",
    "lacquer box",
    "folk embroidery",
    "ceramic figurine",
    "woodblock flower",
    "tapestry bird",
    "floral glass vase",
    "enamel ornament",
    "delftware tile",
    "cloisonne floral",
    "lace textile",
    "dollhouse miniature",
    "illuminated manuscript",
    "folk woodcarving",
    "kimono pattern",
    "painted wooden box",
)

_AIC_FIELDS: Final[str] = (
    "id,title,date_display,place_of_origin,artist_display,"
    "medium_display,dimensions,department_title,image_id,alt_image_ids"
)


class MuseumClientError(BotCoreError):
    """Raised when museum discovery or image retrieval fails across all providers."""


@dataclass(frozen=True)
class MuseumArtifact:
    """Verified public-domain museum artifact with 1..N real photo URLs."""

    unique_id: str
    museum_name: str
    title: str
    date_display: str
    origin: str
    artist: str
    medium: str
    dimensions: str
    department: str
    object_url: str
    image_urls: tuple[str, ...]


def _as_clean_str(raw: JsonValue) -> str:
    return raw.strip() if isinstance(raw, str) else ""


def _parse_str_list(raw: JsonValue) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return tuple(out)


def _normalize_image_bytes(raw_bytes: bytes) -> bytes:
    """Validates image bytes and proportionally downscales oversized photos without cropping."""
    if not raw_bytes:
        msg = "Empty museum image payload"
        raise MuseumClientError(msg)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width < _MIN_IMAGE_EDGE_PX or height < _MIN_IMAGE_EDGE_PX:
                msg = f"Museum image too small ({width}x{height})"
                raise MuseumClientError(msg)
            needs_resize = max(width, height) > _MAX_IMAGE_EDGE_PX or len(raw_bytes) > _MAX_IMAGE_BYTES
            fmt = (img.format or "").upper()
            if not needs_resize and fmt in ("JPEG", "PNG", "WEBP"):
                return raw_bytes
            rgb = img.convert("RGB")
            rgb.thumbnail((_MAX_IMAGE_EDGE_PX, _MAX_IMAGE_EDGE_PX), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=_JPEG_QUALITY, optimize=True)
            return buf.getvalue()
    except (UnidentifiedImageError, OSError) as exc:
        msg = f"Invalid museum image payload: {exc}"
        raise MuseumClientError(msg) from exc


def _parse_met_object(payload: dict[str, JsonValue]) -> MuseumArtifact | None:
    if payload.get("isPublicDomain") is not True:
        return None
    raw_id = payload.get("objectID")
    if not isinstance(raw_id, int):
        return None
    primary = _as_clean_str(payload.get("primaryImageSmall")) or _as_clean_str(payload.get("primaryImage"))
    if not primary:
        return None
    extras = _parse_str_list(payload.get("additionalImages"))
    deduped_urls: list[str] = [primary]
    for url in extras:
        if url not in deduped_urls:
            deduped_urls.append(url)
        if len(deduped_urls) >= _MAX_CAROUSEL_IMAGES:
            break

    title = _as_clean_str(payload.get("title"))
    if not title:
        return None
    origin_parts = [
        part
        for part in (
            _as_clean_str(payload.get("culture")),
            _as_clean_str(payload.get("country")),
        )
        if part
    ]
    object_url = _as_clean_str(payload.get("objectURL")) or f"https://www.metmuseum.org/art/collection/search/{raw_id}"
    return MuseumArtifact(
        unique_id=f"met:{raw_id}",
        museum_name="The Metropolitan Museum of Art",
        title=title,
        date_display=_as_clean_str(payload.get("objectDate")),
        origin=", ".join(dict.fromkeys(origin_parts)),
        artist=_as_clean_str(payload.get("artistDisplayName")),
        medium=_as_clean_str(payload.get("medium")),
        dimensions=_as_clean_str(payload.get("dimensions")),
        department=_as_clean_str(payload.get("department")),
        object_url=object_url,
        image_urls=tuple(deduped_urls),
    )


def _parse_aic_item(item: dict[str, JsonValue], *, iiif_base: str) -> MuseumArtifact | None:
    raw_id = item.get("id")
    if not isinstance(raw_id, int):
        return None
    image_id = _as_clean_str(item.get("image_id"))
    title = _as_clean_str(item.get("title"))
    if not image_id or not title:
        return None
    alt_ids = _parse_str_list(item.get("alt_image_ids"))
    image_ids: list[str] = [image_id]
    for alt in alt_ids:
        if alt not in image_ids:
            image_ids.append(alt)
        if len(image_ids) >= _MAX_CAROUSEL_IMAGES:
            break
    base = iiif_base.rstrip("/")
    image_urls = tuple(f"{base}/{img_id}/full/843,/0/default.jpg" for img_id in image_ids)
    return MuseumArtifact(
        unique_id=f"aic:{raw_id}",
        museum_name="Art Institute of Chicago",
        title=title,
        date_display=_as_clean_str(item.get("date_display")),
        origin=_as_clean_str(item.get("place_of_origin")),
        artist=_as_clean_str(item.get("artist_display")),
        medium=_as_clean_str(item.get("medium_display")),
        dimensions=_as_clean_str(item.get("dimensions")),
        department=_as_clean_str(item.get("department_title")),
        object_url=f"https://www.artic.edu/artworks/{raw_id}",
        image_urls=image_urls,
    )


class MuseumClient:
    """Async open-access museum discovery and image download client."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self._http = http_client
        self._timeout = timeout_sec

    async def _pick_from_met(
        self,
        *,
        query: str,
        excluded_ids: frozenset[str],
    ) -> MuseumArtifact | None:
        resp = await get_with_transient_retry(
            self._http,
            f"{_MET_BASE_URL}/search",
            params={"hasImages": "true", "q": query},
            timeout_sec=self._timeout,
            max_attempts=_MAX_ATTEMPTS,
            base_delay_sec=_RETRY_DELAY_SEC,
            service_label="MetMuseum search",
        )
        resp.raise_for_status()
        raw_payload: JsonValue = resp.json()
        if not isinstance(raw_payload, dict):
            return None
        raw_ids = raw_payload.get("objectIDs")
        if not isinstance(raw_ids, list) or not raw_ids:
            return None
        int_ids = [
            oid
            for oid in raw_ids
            if isinstance(oid, int) and f"met:{oid}" not in excluded_ids
        ]
        if not int_ids:
            return None

        best_single: MuseumArtifact | None = None
        pool = list(int_ids)
        probes = min(_MAX_CANDIDATE_PROBES, len(pool))
        for _ in range(probes):
            oid = pool.pop(secrets.randbelow(len(pool)))
            obj_resp = await get_with_transient_retry(
                self._http,
                f"{_MET_BASE_URL}/objects/{oid}",
                params={},
                timeout_sec=self._timeout,
                max_attempts=_MAX_ATTEMPTS,
                base_delay_sec=_RETRY_DELAY_SEC,
                service_label="MetMuseum object",
            )
            if obj_resp.status_code != _HTTP_OK:
                continue
            obj_payload: JsonValue = obj_resp.json()
            if not isinstance(obj_payload, dict):
                continue
            artifact = _parse_met_object(obj_payload)
            if artifact is None:
                continue
            if len(artifact.image_urls) >= _MIN_CAROUSEL_IMAGES:
                return artifact
            if best_single is None:
                best_single = artifact
        return best_single

    async def _pick_from_aic(
        self,
        *,
        query: str,
        excluded_ids: frozenset[str],
    ) -> MuseumArtifact | None:
        resp = await get_with_transient_retry(
            self._http,
            f"{_AIC_BASE_URL}/artworks/search",
            params={
                "q": query,
                "query[term][is_public_domain]": "true",
                "fields": _AIC_FIELDS,
                "limit": 25,
            },
            timeout_sec=self._timeout,
            max_attempts=_MAX_ATTEMPTS,
            base_delay_sec=_RETRY_DELAY_SEC,
            service_label="ArtInstituteChicago search",
        )
        resp.raise_for_status()
        raw_payload: JsonValue = resp.json()
        if not isinstance(raw_payload, dict):
            return None
        cfg = raw_payload.get("config")
        iiif_base = (
            _as_clean_str(cfg.get("iiif_url"))
            if isinstance(cfg, dict)
            else ""
        ) or _AIC_DEFAULT_IIIF
        raw_data = raw_payload.get("data")
        if not isinstance(raw_data, list):
            return None

        candidates: list[MuseumArtifact] = []
        for entry in raw_data:
            if not isinstance(entry, dict):
                continue
            artifact = _parse_aic_item(entry, iiif_base=iiif_base)
            if artifact is not None and artifact.unique_id not in excluded_ids:
                candidates.append(artifact)
        if not candidates:
            return None
        multi = [item for item in candidates if len(item.image_urls) >= _MIN_CAROUSEL_IMAGES]
        pool = multi if multi else candidates
        return pool[secrets.randbelow(len(pool))]

    async def pick_random_object(
        self,
        *,
        excluded_ids: Iterable[str] = (),
    ) -> MuseumArtifact:
        """Selects one verified public-domain museum artifact avoiding `excluded_ids`."""
        excluded = frozenset(excluded_ids)
        topics = list(_CURATED_TOPICS)
        providers = [self._pick_from_met, self._pick_from_aic]
        if secrets.randbelow(2) == 1:
            providers.reverse()

        errors: list[str] = []
        for provider in providers:
            query = topics[secrets.randbelow(len(topics))]
            try:
                artifact = await provider(query=query, excluded_ids=excluded)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Museum provider {} failed for '{}': {}", provider.__name__, query, exc)
                errors.append(f"{provider.__name__}: {exc}")
                continue
            if artifact is not None:
                return artifact

        detail = "; ".join(errors) if errors else "no matching public-domain objects found"
        msg = f"Failed to discover a museum artifact: {detail}"
        raise MuseumClientError(msg)

    async def download_images(
        self,
        urls: Iterable[str],
        *,
        max_images: int = _MAX_CAROUSEL_IMAGES,
    ) -> tuple[bytes, ...]:
        """Downloads and normalizes up to `max_images` full-frame photos without cropping."""
        selected = list(urls)[:max_images]
        out: list[bytes] = []
        for url in selected:
            try:
                resp = await get_with_transient_retry(
                    self._http,
                    url,
                    params={},
                    timeout_sec=_IMAGE_TIMEOUT_SEC,
                    max_attempts=_MAX_ATTEMPTS,
                    base_delay_sec=_RETRY_DELAY_SEC,
                    service_label="Museum image download",
                )
                resp.raise_for_status()
                normalized = await asyncio.to_thread(_normalize_image_bytes, resp.content)
                out.append(normalized)
            except (httpx.HTTPError, MuseumClientError) as exc:
                logger.warning("Skipping museum image {}: {}", url, exc)
                continue
        if not out:
            msg = "Failed to download any valid museum artifact image"
            raise MuseumClientError(msg)
        return tuple(out)
