"""Deterministic Telegram Bot API 10+ Rich Message builder (`InputRichMessage`).

Responsibility:
    Converts a structured `ComposedDigest` (`greeting`, semantic `blocks` with
    optional `section_id`, `closing`) into typed `aiogram` `InputRichMessage`
    blocks with deterministic spacing and native `InputRichBlockDivider`
    separators strictly between semantic blocks, plus maps, photo/slideshow
    carousels, and collapsible `<details>` accordions.

Invariants:
    - All `RichText` and `InputRichBlock` nodes are constructed via typed `aiogram`
      Pydantic models (`InputRichBlockParagraph`, `InputRichBlockDivider`,
      `InputRichBlockMap`, `InputRichBlockPhoto`, `InputRichBlockSlideshow`,
      `InputRichBlockDetails`).
    - Zero regex markers and zero layout heuristics: greeting separates from the
      first block by a blank line, every two semantic blocks separate by exactly
      one `InputRichBlockDivider`, and closing separates by a blank line.
    - Never emits leading, trailing, or consecutive `InputRichBlockDivider` blocks.
    - Zero `Any`, zero `object`, zero module-level mutable state.

Dependencies:
    collections.abc, html.parser, re, typing, aiogram.types,
    bot_core.application.pipeline.artifacts.

Extension Point:
    Add new rich block builders (e.g. `InputRichBlockList`, `InputRichBlockSectionHeading`)
    here for future modifiers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Final

from aiogram.types import (
    BufferedInputFile,
    InputMediaPhoto,
    InputRichBlockDetails,
    InputRichBlockDivider,
    InputRichBlockMap,
    InputRichBlockParagraph,
    InputRichBlockPhoto,
    InputRichBlockSlideshow,
    InputRichBlockUnion,
    InputRichMessage,
    Location,
    RichBlockCaption,
    RichTextBold,
    RichTextCode,
    RichTextItalic,
    RichTextSpoiler,
    RichTextStrikethrough,
    RichTextUnderline,
    RichTextUnion,
    RichTextUrl,
)

from bot_core.application.pipeline.artifacts import MediaAsset, RichSection

_DEFAULT_MAP_ZOOM: Final[int] = 10


def _collapse_nodes(nodes: list[RichTextUnion]) -> RichTextUnion:
    """Normalizes a list of `RichTextUnion` fragments into a compact `RichTextUnion`."""
    cleaned: list[RichTextUnion] = [node for node in nodes if node != ""]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    return cleaned


def _wrap_tag(tag: str, inner: RichTextUnion, href: str) -> RichTextUnion:
    """Wraps a `RichTextUnion` fragment in the matching typed `aiogram` style node."""
    if tag == "a" and href.startswith(("http://", "https://")):
        return RichTextUrl(text=inner, url=href)
    wrapped: RichTextUnion = inner
    if tag in {"b", "strong"}:
        wrapped = RichTextBold(text=inner)
    elif tag in {"i", "em"}:
        wrapped = RichTextItalic(text=inner)
    elif tag == "u":
        wrapped = RichTextUnderline(text=inner)
    elif tag in {"s", "strike", "del"}:
        wrapped = RichTextStrikethrough(text=inner)
    elif tag == "code":
        wrapped = RichTextCode(text=inner)
    elif tag == "tg-spoiler":
        wrapped = RichTextSpoiler(text=inner)
    return wrapped


class _RichTextHtmlParser(HTMLParser):
    """Stack-based HTML parser converting basic inline Telegram HTML to `RichTextUnion`."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[str, str, list[RichTextUnion]]] = [("", "", [])]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.lower()
        href = ""
        if normalized == "a":
            for key, value in attrs:
                if key.lower() == "href" and value is not None:
                    href = value.strip()
                    break
        self._stack.append((normalized, href, []))

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        if len(self._stack) <= 1:
            return
        top_tag, href, children = self._stack.pop()
        if top_tag != normalized:
            self._stack[-1][2].extend(children)
            return
        wrapped = _wrap_tag(top_tag, _collapse_nodes(children), href)
        self._stack[-1][2].append(wrapped)

    def handle_data(self, data: str) -> None:
        if data:
            self._stack[-1][2].append(data)

    def finish(self) -> RichTextUnion:
        while len(self._stack) > 1:
            top_tag, href, children = self._stack.pop()
            self._stack[-1][2].append(_wrap_tag(top_tag, _collapse_nodes(children), href))
        return _collapse_nodes(self._stack[0][2])


def html_to_rich_text(raw_html: str) -> RichTextUnion:
    """Converts basic inline Telegram HTML into typed `aiogram` `RichTextUnion` nodes."""
    parser = _RichTextHtmlParser()
    parser.feed(raw_html)
    parser.close()
    return parser.finish()


@dataclass(frozen=True)
class ComposedBlock:
    """Single semantic digest block with optional attached visual `RichSection` ID."""

    text: str
    section_id: str | None = None


@dataclass(frozen=True)
class ComposedDigest:
    """Structured digest submitted by the composer (zero regex markers or heuristics)."""

    greeting: str
    blocks: tuple[ComposedBlock, ...]
    closing: str


def _capitalize_leading_letter(text: str) -> str:
    """Ensures the first alphabetical character of a greeting is uppercase (skipping leading tags)."""
    in_tag = False
    for idx, ch in enumerate(text):
        if ch == "<":
            in_tag = True
            continue
        if ch == ">":
            in_tag = False
            continue
        if in_tag or ch.isspace():
            continue
        if ch.isalpha() and ch.islower():
            return text[:idx] + ch.upper() + text[idx + 1 :]
        return text
    return text


def render_composed_digest_html(composed: ComposedDigest) -> str:
    """Renders a clean Telegram HTML preview string from `ComposedDigest` for DB persistence."""
    parts: list[str] = []
    greeting_html = _capitalize_leading_letter(composed.greeting.strip())
    if greeting_html:
        parts.append(greeting_html)
    parts.extend(block.text.strip() for block in composed.blocks if block.text.strip())
    if composed.closing.strip():
        parts.append(composed.closing.strip())
    return "\n\n".join(parts)


def build_rich_digest(
    composed: ComposedDigest,
    sections: Sequence[RichSection],
) -> InputRichMessage:
    """Deterministically assembles `ComposedDigest` and `RichSection`s into `InputRichMessage`."""
    section_map: dict[str, RichSection] = {sec.section_id: sec for sec in sections}
    placed_ids: set[str] = set()
    out_blocks: list[InputRichBlockUnion] = []

    greeting = _capitalize_leading_letter(composed.greeting.strip())
    closing = composed.closing.strip()
    non_empty_blocks = [b for b in composed.blocks if b.text.strip()]
    if not non_empty_blocks:
        msg = "Cannot assemble InputRichMessage with zero content blocks"
        raise ValueError(msg)

    closing_merged = False
    last_idx = len(non_empty_blocks) - 1
    for idx, item in enumerate(non_empty_blocks):
        if idx > 0:
            out_blocks.append(InputRichBlockDivider())

        para_text = item.text.strip()
        if idx == 0 and greeting:
            para_text = f"{greeting}\n\n{para_text}"

        sec = section_map.get(item.section_id) if item.section_id is not None else None
        has_attached_section = sec is not None and item.section_id not in placed_ids

        if idx == last_idx and closing and not has_attached_section:
            para_text = f"{para_text}\n\n{closing}"
            closing_merged = True

        out_blocks.append(InputRichBlockParagraph(text=html_to_rich_text(para_text)))

        if has_attached_section and sec is not None and item.section_id is not None:
            out_blocks.extend(sec.blocks)
            placed_ids.add(item.section_id)

    for sec in sections:
        if sec.section_id not in placed_ids:
            out_blocks.append(InputRichBlockDivider())
            out_blocks.extend(sec.blocks)
            placed_ids.add(sec.section_id)

    if closing and not closing_merged:
        out_blocks.append(InputRichBlockParagraph(text=html_to_rich_text(closing)))

    return InputRichMessage(blocks=out_blocks)

def build_map_block(
    lat: float,
    lon: float,
    *,
    caption: str = "",
    zoom: int = _DEFAULT_MAP_ZOOM,
) -> InputRichBlockMap:
    """Builds an interactive inline map block pinned at `(lat, lon)`."""
    return InputRichBlockMap(
        location=Location(latitude=lat, longitude=lon),
        zoom=zoom,
        caption=RichBlockCaption(text=caption) if caption else None,
    )


def build_photo_or_slideshow_block(
    assets: Sequence[MediaAsset],
    *,
    slideshow_caption: str = "",
) -> InputRichBlockPhoto | InputRichBlockSlideshow:
    """Builds a single `InputRichBlockPhoto` or swipeable `InputRichBlockSlideshow` carousel."""
    if not assets:
        msg = "Cannot build photo/slideshow block from empty MediaAsset sequence"
        raise ValueError(msg)

    photo_blocks: list[InputRichBlockPhoto] = [
        InputRichBlockPhoto(
            photo=InputMediaPhoto(
                media=BufferedInputFile(asset.image_bytes, filename=asset.filename),
            ),
            caption=RichBlockCaption(text=asset.caption) if asset.caption else None,
        )
        for asset in assets
    ]
    if len(photo_blocks) == 1:
        return photo_blocks[0]
    return InputRichBlockSlideshow(
        blocks=list(photo_blocks),
        caption=RichBlockCaption(text=slideshow_caption) if slideshow_caption else None,
    )


def build_details_block(
    *,
    summary: str,
    paragraphs: Sequence[str],
    footer_link: tuple[str, str] | None = None,
    is_open: bool = False,
) -> InputRichBlockDetails:
    """Builds a native collapsible `<details>` accordion block with optional verified URL."""
    inner_blocks: list[InputRichBlockUnion] = [
        InputRichBlockParagraph(text=html_to_rich_text(paragraph))
        for paragraph in paragraphs
        if paragraph.strip()
    ]
    if footer_link is not None:
        link_label, link_url = footer_link
        inner_blocks.append(
            InputRichBlockParagraph(
                text=["Источник: ", RichTextUrl(text=link_label, url=link_url)],
            )
        )
    return InputRichBlockDetails(
        summary=RichTextBold(text=summary),
        blocks=inner_blocks,
        is_open=is_open,
    )
