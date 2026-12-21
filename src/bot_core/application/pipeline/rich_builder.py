"""Deterministic Telegram Bot API 10+ Rich Message builder (`InputRichMessage`).

Responsibility:
    Converts composer prose containing basic Telegram inline HTML and standalone
    `[[section:<id>]]` markers into typed `aiogram` `InputRichMessage` blocks,
    and constructs native tables, maps, photo/slideshow carousels, and collapsible
    `<details>` sections without any legacy `sendMessage` fallback.

Invariants:
    - All `RichText` and `InputRichBlock` nodes are constructed via typed `aiogram`
      Pydantic models (`InputRichBlockParagraph`, `InputRichBlockTable`,
      `InputRichBlockMap`, `InputRichBlockPhoto`, `InputRichBlockSlideshow`,
      `InputRichBlockDetails`).
    - Every produced `RichSection` is guaranteed to appear in the output: sections
      referenced via `[[section:<id>]]` are placed inline; any omitted sections are
      appended cleanly at the end; unknown markers are stripped.
    - Zero `Any`, zero `object`, zero module-level mutable state.

Dependencies:
    collections.abc, html.parser, re, typing, aiogram.types,
    bot_core.application.pipeline.artifacts, bot_core.domain.formatting.

Extension Point:
    Add new rich block builders (e.g. `InputRichBlockList`, `InputRichBlockDivider`)
    here for future modifiers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from html.parser import HTMLParser
from typing import Final

from aiogram.types import (
    BufferedInputFile,
    InputMediaPhoto,
    InputRichBlockDetails,
    InputRichBlockMap,
    InputRichBlockParagraph,
    InputRichBlockPhoto,
    InputRichBlockSlideshow,
    InputRichBlockTable,
    InputRichBlockUnion,
    InputRichMessage,
    Location,
    RichBlockCaption,
    RichBlockTableCell,
    RichTextBold,
    RichTextCode,
    RichTextItalic,
    RichTextSpoiler,
    RichTextStrikethrough,
    RichTextUnderline,
    RichTextUnion,
    RichTextUrl,
)

from bot_core.application.pipeline.artifacts import MediaAsset, RichSection, WeatherReport
from bot_core.domain.formatting import format_signed_float, format_signed_int, format_temp_c

_SECTION_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*\[\[section:([a-z0-9_]+)\]\]\s*$",
    re.MULTILINE,
)
_INLINE_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"\[\[section:[a-z0-9_]+\]\]")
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


def _text_chunk_to_paragraphs(chunk: str) -> list[InputRichBlockParagraph]:
    """Splits a prose chunk on blank lines into non-empty `InputRichBlockParagraph` blocks."""
    paragraphs: list[InputRichBlockParagraph] = []
    for raw_para in re.split(r"\n{2,}", chunk.strip()):
        cleaned = _INLINE_MARKER_RE.sub("", raw_para).strip()
        if not cleaned:
            continue
        paragraphs.append(InputRichBlockParagraph(text=html_to_rich_text(cleaned)))
    return paragraphs


def strip_section_markers(composer_text: str) -> str:
    """Removes `[[section:<id>]]` markers for clean plain/HTML preview persistence in DB."""
    without_markers = _SECTION_MARKER_RE.sub("", composer_text)
    without_inline = _INLINE_MARKER_RE.sub("", without_markers)
    return re.sub(r"\n{3,}", "\n\n", without_inline).strip()


def build_rich_digest(
    composer_text: str,
    sections: Sequence[RichSection],
) -> InputRichMessage:
    """Assembles composer prose and inline `RichSection`s into a single `InputRichMessage`."""
    section_map: dict[str, RichSection] = {sec.section_id: sec for sec in sections}
    placed_ids: set[str] = set()
    blocks: list[InputRichBlockUnion] = []

    cursor = 0
    for match in _SECTION_MARKER_RE.finditer(composer_text):
        before = composer_text[cursor : match.start()]
        blocks.extend(_text_chunk_to_paragraphs(before))
        section_id = match.group(1)
        section = section_map.get(section_id)
        if section is not None and section_id not in placed_ids:
            blocks.extend(section.blocks)
            placed_ids.add(section_id)
        cursor = match.end()

    blocks.extend(_text_chunk_to_paragraphs(composer_text[cursor:]))

    for section in sections:
        if section.section_id not in placed_ids:
            blocks.extend(section.blocks)
            placed_ids.add(section.section_id)

    if not blocks:
        msg = "Cannot assemble InputRichMessage with zero blocks"
        raise ValueError(msg)

    return InputRichMessage(blocks=blocks)


def _format_report_temp(report: WeatherReport) -> str:
    if report.is_forecast and report.temp_min_c is not None and report.temp_max_c is not None:
        if report.temp_min_c == report.temp_max_c:
            return format_temp_c(report.temp_max_c)
        return f"{format_signed_int(report.temp_min_c)}..{format_temp_c(report.temp_max_c)}"
    if report.temp_c is not None:
        return format_temp_c(report.temp_c)
    return "—"


def _format_report_anomaly(report: WeatherReport) -> str:
    if report.anomaly_c is None:
        return "—"
    return f"{format_signed_float(report.anomaly_c)}°C"


def build_weather_table_block(
    reports: Sequence[WeatherReport],
    *,
    caption: str = "",
) -> InputRichBlockTable:
    """Builds a compact bordered Telegram Rich Table summarizing all tracked cities."""
    rows: list[list[RichBlockTableCell]] = [
        [
            RichBlockTableCell(align="left", valign="middle", text="Место", is_header=True),
            RichBlockTableCell(align="right", valign="middle", text="Темп.", is_header=True),
            RichBlockTableCell(align="right", valign="middle", text="Ощущ.", is_header=True),
            RichBlockTableCell(align="right", valign="middle", text="К норме", is_header=True),
        ]
    ]
    for report in reports:
        feels = format_temp_c(report.feels_like_c) if report.feels_like_c is not None else "—"
        rows.append(
            [
                RichBlockTableCell(align="left", valign="middle", text=report.label),
                RichBlockTableCell(align="right", valign="middle", text=_format_report_temp(report)),
                RichBlockTableCell(align="right", valign="middle", text=feels),
                RichBlockTableCell(
                    align="right",
                    valign="middle",
                    text=_format_report_anomaly(report),
                ),
            ]
        )
    return InputRichBlockTable(
        cells=rows,
        is_bordered=True,
        is_striped=True,
        is_compact=True,
        caption=caption if caption else None,
    )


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
    return InputRichBlockSlideshow(blocks=list(photo_blocks))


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
