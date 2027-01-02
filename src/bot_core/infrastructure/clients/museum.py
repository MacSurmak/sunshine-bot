"""Global museum & folk-craft discovery via Wikimedia Commons Category Random Walk.

Responsibility:
    Performs true cryptographic (`secrets.randbelow`) random walks down the live
    Wikimedia Commons category tree across balanced Russian (including Russian
    North folk crafts & wooden architecture) and worldwide decorative-arts root
    categories — with zero hardcoded museum names and zero API keys — fetches
    high-resolution full-frame photographs with `extmetadata`, and downloads
    Telegram-safe image bytes strictly without cropping.

Invariants:
    - Zero hardcoded museum names; collections/museums emerge organically from
      Wikimedia Commons categories and file `extmetadata`.
    - Balances `russia` (~1/3) vs `world` (~2/3) and root categories using
      historical occurrence counts rather than trusting LLM randomness.
    - Reuses `get_with_transient_retry` from `clients/_http.py` and always sends
      an explicit Wikimedia-compliant `User-Agent` header.
    - Never crops photographs; only downscales oversized images proportionally.
    - Zero `Any`, zero `object`, zero silent `except Exception`.

Dependencies:
    asyncio, html, io, re, secrets, urllib.parse, collections.abc, dataclasses,
    typing, httpx, loguru, PIL, bot_core.domain.exceptions,
    bot_core.domain.formatting, bot_core.infrastructure.clients._http.

Extension Point:
    Adjust root category pools or subcategory stop-words here without modifying
    the modifier or subagent pipeline.
"""

from __future__ import annotations

import asyncio
import html
import io
import re
import secrets
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final
from urllib.parse import quote

import httpx
from loguru import logger
from PIL import Image, UnidentifiedImageError

from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue
from bot_core.infrastructure.clients._http import get_with_transient_retry

_COMMONS_API_URL: Final[str] = "https://commons.wikimedia.org/w/api.php"
_COMMONS_WIKI_BASE: Final[str] = "https://commons.wikimedia.org/wiki/"
_WIKIMEDIA_USER_AGENT: Final[str] = (
    "SunshineBot/3.2 (https://github.com/MacSurmak/sunshine-bot; personal non-commercial digest)"
)

_DEFAULT_TIMEOUT_SEC: Final[float] = 15.0
_IMAGE_TIMEOUT_SEC: Final[float] = 20.0
_MAX_ATTEMPTS: Final[int] = 2
_RETRY_DELAY_SEC: Final[float] = 1.0
_MAX_CAROUSEL_IMAGES: Final[int] = 4
_SUBCAT_LIMIT: Final[int] = 50
_FILE_BATCH_LIMIT: Final[int] = 24
_THUMB_WIDTH_PX: Final[int] = 1280
_MIN_SOURCE_EDGE_PX: Final[int] = 600
_MIN_IMAGE_EDGE_PX: Final[int] = 64
_MAX_IMAGE_EDGE_PX: Final[int] = 2048
_MAX_IMAGE_BYTES: Final[int] = 4 * 1024 * 1024
_JPEG_QUALITY: Final[int] = 88
_MAX_METADATA_CHARS: Final[int] = 900
_MIN_WALK_DEPTH: Final[int] = 1
_MAX_WALK_DEPTH: Final[int] = 3
_MAX_WALK_ATTEMPTS: Final[int] = 5
_RUSSIA_TARGET_SHARE: Final[float] = 1.0 / 3.0
_MIN_RUSSIA_TARGET_SHARE: Final[float] = 0.20
_MAX_RUSSIA_TARGET_SHARE: Final[float] = 0.55
_BALANCE_ROLL_SCALE: Final[int] = 100
_RUSSIA_BOOST_PERCENT: Final[int] = 75
_RUSSIA_DAMPEN_PERCENT: Final[int] = 15
_WEIGHT_TICKET_SCALE: Final[int] = 1000

_ALLOWED_MIMES: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)

_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")

_RUSSIA_ROOT_CATEGORIES: Final[tuple[str, ...]] = (
    "Russian folk art",
    "Russian folk crafts",
    "Russian peasant domestic objects",
    "Wooden architecture in Russia",
    "Lacquerware of Russia",
    "Porcelain of Russia",
)

_WORLD_ROOT_CATEGORIES: Final[tuple[str, ...]] = (
    "Folk art",
    "Decorative arts",
    "Embroidery",
    "Botanical illustrations",
    "Illuminated manuscripts by place of creation",
    "Dollhouses",
    "Porcelain plates",
    "Lacquerware of Japan",
    "Ceramics",
    "Woodcarving",
    "Traditional textiles",
    "Lace",
)

_SUBCAT_BLOCKLIST: Final[tuple[str, ...]] = (
    "by year",
    "by decade",
    "by century",
    "by date",
    "by artist",
    "by creator",
    "by maker",
    "by illustrator",
    "by patron",
    "by owner",
    "by receiver",
    "stub",
    "maintenance",
    "needing",
    "svg",
    "icons",
    "logos",
    "maps",
    "diagrams",
    "wikipedia",
    "commons",
    "categories",
    "users",
    "videos",
    "audio",
    "flags",
    "stamps",
    "coins",
    "templates",
    "black and white",
    "monochrome",
    "people",
    "portraits",
    "books about",
    "exhibitions",
    "stalinist",
    "proverbs",
    "chastushka",
    "ded moroz",
    "crucifix",
    "crucifixion",
    "passion of christ",
    "funeral",
    "funerary",
    "tomb",
    "grave",
    "cemetery",
    "skull",
    "skeleton",
    "reliquary",
    "relic",
    "martyr",
    "torture",
    "weapon",
    "weapons",
    "armor",
    "armour",
    "military",
    "war",
    "battle",
    "ecclesiastical",
    "liturgical",
    "altar",
    "altarpiece",
    "death",
    "mourning",
    "coffin",
)


class MuseumClientError(BotCoreError):
    """Raised when Wikimedia Commons category discovery or image retrieval fails."""


@dataclass(frozen=True)
class CommonsMediaItem:
    """Single verified public Wikimedia Commons photograph with extracted `extmetadata`."""

    page_id: int
    title: str
    image_url: str
    page_url: str
    description: str
    artist: str
    date_display: str
    institution: str
    credit: str
    license_name: str


@dataclass(frozen=True)
class MuseumDiscovery:
    """Result of a random walk to one specific Commons category with 1..4 real photos."""

    unique_id: str
    region_bucket: str
    root_category: str
    leaf_category: str
    category_path: tuple[str, ...]
    category_url: str
    items: tuple[CommonsMediaItem, ...]


def _as_clean_str(raw: JsonValue) -> str:
    return raw.strip() if isinstance(raw, str) else ""


def _strip_html(raw: JsonValue) -> str:
    text = _as_clean_str(raw)
    if not text:
        return ""
    no_tags = _HTML_TAG_RE.sub(" ", text)
    unescaped = html.unescape(no_tags)
    collapsed = _WHITESPACE_RE.sub(" ", unescaped).strip()
    if len(collapsed) > _MAX_METADATA_CHARS:
        return collapsed[:_MAX_METADATA_CHARS].rstrip() + "…"
    return collapsed


def _extract_meta_field(extmeta: dict[str, JsonValue], key: str) -> str:
    entry = extmeta.get(key)
    if isinstance(entry, dict):
        return _strip_html(entry.get("value"))
    return ""


def _clean_category_name(raw_title: str) -> str:
    cleaned = raw_title.strip()
    if cleaned.startswith("Category:"):
        return cleaned.removeprefix("Category:").strip()
    return cleaned


def _category_url(category_name: str) -> str:
    slug = quote(category_name.replace(" ", "_"), safe=":/(),-")
    return f"{_COMMONS_WIKI_BASE}Category:{slug}"


def _is_clean_subcategory(name: str) -> bool:
    lowered = name.casefold()
    return not any(token in lowered for token in _SUBCAT_BLOCKLIST)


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


def _pick_region_bucket(
    region_counts: Mapping[str, int],
    *,
    region_multipliers: Mapping[str, float] | None = None,
) -> str:
    """Balances `russia` and `world` against history with gentle feedback-driven shift."""
    r_mult = region_multipliers.get("russia", 1.0) if region_multipliers is not None else 1.0
    w_mult = region_multipliers.get("world", 1.0) if region_multipliers is not None else 1.0
    r_w = _RUSSIA_TARGET_SHARE * r_mult
    w_w = (1.0 - _RUSSIA_TARGET_SHARE) * w_mult
    target_share = r_w / (r_w + w_w)
    r_cnt = region_counts.get("russia", 0)
    w_cnt = region_counts.get("world", 0)
    total = r_cnt + w_cnt
    if total == 0:
        threshold = round(target_share * _BALANCE_ROLL_SCALE)
    elif (r_cnt / total) < target_share:
        threshold = _RUSSIA_BOOST_PERCENT
    else:
        threshold = _RUSSIA_DAMPEN_PERCENT
    return "russia" if secrets.randbelow(_BALANCE_ROLL_SCALE) < threshold else "world"


def pick_balanced_root(
    roots: tuple[str, ...],
    *,
    root_counts: Mapping[str, int],
    root_multipliers: Mapping[str, float] | None = None,
) -> str:
    """Weighted cryptographic root pick combining anti-repeat balance and reaction feedback."""
    tickets: list[int] = []
    for cat in roots:
        usage_weight = 1.0 / float(1 + root_counts.get(cat, 0))
        mult = root_multipliers.get(cat, 1.0) if root_multipliers is not None else 1.0
        tickets.append(max(1, round(usage_weight * mult * _WEIGHT_TICKET_SCALE)))
    draw = secrets.randbelow(sum(tickets))
    acc = 0
    for cat, ticket in zip(roots, tickets, strict=True):
        acc += ticket
        if draw < acc:
            return cat
    return roots[-1]


def pick_weighted_category(
    candidates: Sequence[str],
    *,
    category_multipliers: Mapping[str, float] | None = None,
) -> str:
    """Cryptographic weighted subcategory pick driven by universal `feedback_multiplier`."""
    tickets = [
        max(
            1,
            round(
                (category_multipliers.get(cat, 1.0) if category_multipliers is not None else 1.0)
                * _WEIGHT_TICKET_SCALE
            ),
        )
        for cat in candidates
    ]
    draw = secrets.randbelow(sum(tickets))
    acc = 0
    for cat, ticket in zip(candidates, tickets, strict=True):
        acc += ticket
        if draw < acc:
            return cat
    return candidates[-1]


def _parse_commons_page(
    page: dict[str, JsonValue],
    *,
    excluded_ids: frozenset[str],
) -> CommonsMediaItem | None:
    raw_pid = page.get("pageid")
    info_list = page.get("imageinfo")
    if (
        not isinstance(raw_pid, int)
        or f"commons:{raw_pid}" in excluded_ids
        or not isinstance(info_list, list)
        or not info_list
        or not isinstance(info_list[0], dict)
    ):
        return None
    first_info = info_list[0]
    mime = _as_clean_str(first_info.get("mime")).casefold()
    width = first_info.get("width")
    height = first_info.get("height")
    image_url = _as_clean_str(first_info.get("thumburl")) or _as_clean_str(first_info.get("url"))
    page_url = _as_clean_str(first_info.get("descriptionurl"))
    if (
        mime not in _ALLOWED_MIMES
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < _MIN_SOURCE_EDGE_PX
        or height < _MIN_SOURCE_EDGE_PX
        or not image_url
        or not page_url
    ):
        return None
    raw_title = _as_clean_str(page.get("title")).removeprefix("File:").strip()

    raw_ext = first_info.get("extmetadata")
    extmeta: dict[str, JsonValue] = raw_ext if isinstance(raw_ext, dict) else {}
    obj_name = _extract_meta_field(extmeta, "ObjectName")
    desc = _extract_meta_field(extmeta, "ImageDescription")
    return CommonsMediaItem(
        page_id=raw_pid,
        title=obj_name or raw_title,
        image_url=image_url,
        page_url=page_url,
        description=desc,
        artist=_extract_meta_field(extmeta, "Artist"),
        date_display=_extract_meta_field(extmeta, "DateTimeOriginal"),
        institution=_extract_meta_field(extmeta, "Institution"),
        credit=_extract_meta_field(extmeta, "Credit"),
        license_name=_extract_meta_field(extmeta, "LicenseShortName"),
    )


class MuseumClient:
    """Async global Wikimedia Commons random-walk discovery and image download client."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self._http = http_client
        self._timeout = timeout_sec

    async def _list_subcategories(self, category_name: str) -> list[str]:
        resp = await get_with_transient_retry(
            self._http,
            _COMMONS_API_URL,
            params={
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{category_name}",
                "cmtype": "subcat",
                "cmlimit": _SUBCAT_LIMIT,
                "format": "json",
                "formatversion": "2",
            },
            headers={"User-Agent": _WIKIMEDIA_USER_AGENT},
            timeout_sec=self._timeout,
            max_attempts=_MAX_ATTEMPTS,
            base_delay_sec=_RETRY_DELAY_SEC,
            service_label="WikimediaCommons subcats",
        )
        resp.raise_for_status()
        payload: JsonValue = resp.json()
        if not isinstance(payload, dict):
            return []
        query_block = payload.get("query")
        if not isinstance(query_block, dict):
            return []
        members = query_block.get("categorymembers")
        if not isinstance(members, list):
            return []
        out: list[str] = []
        for entry in members:
            if not isinstance(entry, dict):
                continue
            name = _clean_category_name(_as_clean_str(entry.get("title")))
            if name and _is_clean_subcategory(name):
                out.append(name)
        return out

    async def _fetch_category_files(
        self,
        category_name: str,
        *,
        excluded_ids: frozenset[str],
    ) -> list[CommonsMediaItem]:
        resp = await get_with_transient_retry(
            self._http,
            _COMMONS_API_URL,
            params={
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": f"Category:{category_name}",
                "gcmtype": "file",
                "gcmlimit": _FILE_BATCH_LIMIT,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": _THUMB_WIDTH_PX,
                "format": "json",
                "formatversion": "2",
            },
            headers={"User-Agent": _WIKIMEDIA_USER_AGENT},
            timeout_sec=self._timeout,
            max_attempts=_MAX_ATTEMPTS,
            base_delay_sec=_RETRY_DELAY_SEC,
            service_label="WikimediaCommons files",
        )
        resp.raise_for_status()
        payload: JsonValue = resp.json()
        if not isinstance(payload, dict):
            return []
        query_block = payload.get("query")
        if not isinstance(query_block, dict):
            return []
        pages = query_block.get("pages")
        if not isinstance(pages, list):
            return []
        items: list[CommonsMediaItem] = []
        for page in pages:
            if not isinstance(page, dict):
                continue
            parsed = _parse_commons_page(page, excluded_ids=excluded_ids)
            if parsed is not None:
                items.append(parsed)
        return items

    async def _walk_from_root(
        self,
        *,
        region_bucket: str,
        root_category: str,
        excluded_ids: frozenset[str],
        excluded_categories: frozenset[str],
        category_multipliers: Mapping[str, float] | None = None,
    ) -> MuseumDiscovery | None:
        trail: list[str] = [root_category]
        target_depth = _MIN_WALK_DEPTH + secrets.randbelow(_MAX_WALK_DEPTH - _MIN_WALK_DEPTH + 1)
        current = root_category
        for _ in range(target_depth):
            subcats = await self._list_subcategories(current)
            fresh = [
                cat for cat in subcats if cat not in trail and cat not in excluded_categories
            ]
            if not fresh:
                break
            current = pick_weighted_category(fresh, category_multipliers=category_multipliers)
            trail.append(current)

        # Backtrack up the trail if the deepest leaf has no eligible images.
        for depth_idx in range(len(trail) - 1, -1, -1):
            candidate_cat = trail[depth_idx]
            if depth_idx > 0 and candidate_cat in excluded_categories:
                continue
            files = await self._fetch_category_files(candidate_cat, excluded_ids=excluded_ids)
            if not files:
                continue
            pool = list(files)
            chosen: list[CommonsMediaItem] = []
            for _ in range(min(_MAX_CAROUSEL_IMAGES, len(pool))):
                chosen.append(pool.pop(secrets.randbelow(len(pool))))
            effective_path = tuple(trail[: depth_idx + 1])
            return MuseumDiscovery(
                unique_id=f"commons_cat:{candidate_cat}",
                region_bucket=region_bucket,
                root_category=root_category,
                leaf_category=candidate_cat,
                category_path=effective_path,
                category_url=_category_url(candidate_cat),
                items=tuple(chosen),
            )
        return None

    async def discover_random_object(
        self,
        *,
        excluded_ids: Iterable[str] = (),
        excluded_categories: Iterable[str] = (),
        region_counts: Mapping[str, int] | None = None,
        root_counts: Mapping[str, int] | None = None,
        region_multipliers: Mapping[str, float] | None = None,
        root_multipliers: Mapping[str, float] | None = None,
        category_multipliers: Mapping[str, float] | None = None,
    ) -> MuseumDiscovery:
        """Runs a balanced cryptographic random walk over Wikimedia Commons categories."""
        ex_ids = frozenset(excluded_ids)
        ex_cats = frozenset(excluded_categories)
        reg_counts: Mapping[str, int] = region_counts if region_counts is not None else {}
        rt_counts: Mapping[str, int] = root_counts if root_counts is not None else {}

        errors: list[str] = []
        tried_roots: set[str] = set()
        for attempt in range(_MAX_WALK_ATTEMPTS):
            bucket = _pick_region_bucket(reg_counts, region_multipliers=region_multipliers)
            roots = _RUSSIA_ROOT_CATEGORIES if bucket == "russia" else _WORLD_ROOT_CATEGORIES
            remaining = tuple(cat for cat in roots if cat not in tried_roots)
            pool = remaining if remaining else roots
            root_cat = pick_balanced_root(pool, root_counts=rt_counts, root_multipliers=root_multipliers)
            tried_roots.add(root_cat)
            try:
                discovery = await self._walk_from_root(
                    region_bucket=bucket,
                    root_category=root_cat,
                    excluded_ids=ex_ids,
                    excluded_categories=ex_cats,
                    category_multipliers=category_multipliers,
                )
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "Wikimedia Commons walk failed (attempt {}, root='{}'): {}",
                    attempt + 1,
                    root_cat,
                    exc,
                )
                errors.append(f"{root_cat}: {exc}")
                continue
            if discovery is not None:
                return discovery

        detail = "; ".join(errors) if errors else "no eligible categories with high-res photos found"
        msg = f"Failed to discover a museum/craft item via Wikimedia Commons: {detail}"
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
                    headers={"User-Agent": _WIKIMEDIA_USER_AGENT},
                    timeout_sec=_IMAGE_TIMEOUT_SEC,
                    max_attempts=_MAX_ATTEMPTS,
                    base_delay_sec=_RETRY_DELAY_SEC,
                    service_label="WikimediaCommons image download",
                )
                resp.raise_for_status()
                normalized = await asyncio.to_thread(_normalize_image_bytes, resp.content)
                out.append(normalized)
            except (httpx.HTTPError, MuseumClientError) as exc:
                logger.warning("Skipping museum image {}: {}", url, exc)
                continue
        if not out:
            msg = "Failed to download any valid museum/craft image"
            raise MuseumClientError(msg)
        return tuple(out)

    async def download_discovery_images(
        self,
        items: Iterable[CommonsMediaItem],
        *,
        max_images: int = _MAX_CAROUSEL_IMAGES,
    ) -> tuple[tuple[CommonsMediaItem, bytes], ...]:
        """Downloads full-frame images for `items` without cropping, preserving item pairing."""
        selected = list(items)[:max_images]
        out: list[tuple[CommonsMediaItem, bytes]] = []
        for item in selected:
            try:
                resp = await get_with_transient_retry(
                    self._http,
                    item.image_url,
                    params={},
                    headers={"User-Agent": _WIKIMEDIA_USER_AGENT},
                    timeout_sec=_IMAGE_TIMEOUT_SEC,
                    max_attempts=_MAX_ATTEMPTS,
                    base_delay_sec=_RETRY_DELAY_SEC,
                    service_label="WikimediaCommons image download",
                )
                resp.raise_for_status()
                normalized = await asyncio.to_thread(_normalize_image_bytes, resp.content)
                out.append((item, normalized))
            except (httpx.HTTPError, MuseumClientError) as exc:
                logger.warning("Skipping museum image {}: {}", item.image_url, exc)
                continue
        if not out:
            msg = "Failed to download any valid museum/craft image"
            raise MuseumClientError(msg)
        return tuple(out)
