"""LLM-assisted admin context note parser, validation helpers, and persistence service (SSOT).

Responsibility:
    Provides the canonical Single Source of Truth for note date/time parsing,
    finite UTC expiration calculation, past-time guard validation, and
    natural-language note creation via OpenWebUI tool calling (`save_note`).

Invariants:
    - Relative dates are resolved strictly against the application timezone (`settings.tz`).
    - All `expires_at` timestamps are stored in UTC; dated notes expire at 23:59:59
      local time on `event_date`, and undated notes receive a finite 3-day TTL.
    - System prompt is loaded externally via `PromptLoader` (never hardcoded in Python)
      and fails fast with `PromptLoadError` if missing or unreadable.
    - Zero silent fallback: raises `LlmClientError` if the LLM is unreachable or
      fails to invoke `save_note` with a valid summary.

Dependencies:
    datetime, typing, zoneinfo, sqlalchemy, bot_core.config.settings,
    bot_core.domain.sunshine, bot_core.infrastructure.*.

Extension Point:
    Extend `save_note` tool schema with priority or recurring-event fields.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Final
from zoneinfo import ZoneInfo

from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.config.settings import Settings
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue
from bot_core.domain.sunshine import ContextNote
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.prompts.loader import PromptLoader

_NOTE_PROMPT_NAME: Final[str] = "note_parser"
UNDATED_NOTE_TTL_DAYS: Final[int] = 3
_NOON_HOUR: Final[int] = 12

_NOTE_TOOLS: Final[tuple[ToolSchema, ...]] = (
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Saves a structured context note with optional date and time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Краткая и понятная формулировка события на русском языке.",
                    },
                    "event_date": {
                        "type": ["string", "null"],
                        "description": "Дата события в формате YYYY-MM-DD или null.",
                    },
                    "event_time": {
                        "type": ["string", "null"],
                        "description": "Локальное время события HH:MM (24ч) или null.",
                    },
                },
                "required": ["summary", "event_date", "event_time"],
                "additionalProperties": False,
            },
        },
    },
)


def _parse_iso_value[T](raw: JsonValue, parser: Callable[[str], T]) -> T | None:
    """Parses a non-empty JSON string with an ISO-8601 stdlib parser, returning `None` on mismatch."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return parser(cleaned)
    except ValueError:
        return None


def parse_iso_date(raw: JsonValue) -> date | None:
    """Parses an optional ISO-8601 date string (`YYYY-MM-DD`) into `date`."""
    return _parse_iso_value(raw, date.fromisoformat)


def parse_iso_time(raw: JsonValue) -> time | None:
    """Parses an optional ISO-8601 time string (`HH:MM` or `HH:MM:SS`) into `time`."""
    return _parse_iso_value(raw, time.fromisoformat)


def compute_note_expires_at(
    *,
    event_date: date | None,
    now_local: datetime,
    tz: ZoneInfo,
) -> datetime:
    """Computes canonical UTC expiration for dated and undated notes."""
    if event_date is not None:
        end_of_day_local = datetime.combine(
            event_date,
            time(23, 59, 59),
            tzinfo=tz,
        )
        return end_of_day_local.astimezone(UTC)
    return now_local.astimezone(UTC) + timedelta(days=UNDATED_NOTE_TTL_DAYS)


def validate_note_not_in_past(
    *,
    event_date: date | None,
    event_time: time | None,
    now_local: datetime,
) -> str | None:
    """Returns a diagnostic error string when a note targets an already-elapsed time today."""
    if event_date is None or event_time is None:
        return None
    if event_date == now_local.date() and event_time < now_local.time().replace(second=0, microsecond=0):
        suggested = ""
        if event_time.hour < _NOON_HOUR:
            pm_hour = event_time.hour + _NOON_HOUR
            if pm_hour > now_local.hour or (pm_hour == now_local.hour and event_time.minute >= now_local.minute):
                suggested = f" If the user meant evening, use {pm_hour:02d}:{event_time.minute:02d}."
        return (
            f"Requested time {event_time.strftime('%H:%M')} on {event_date.isoformat()} "
            f"is already in the past (current local time is {now_local.strftime('%H:%M')}).{suggested}"
        )
    return None



class NotePastTimeError(BotCoreError):
    """Raised when a structured note targets an already-elapsed time today."""


async def create_structured_note(
    *,
    session: AsyncSession,
    author_telegram_id: int,
    raw_text: str,
    summary: str,
    event_date: date | None,
    event_time: time | None,
    now_local: datetime,
    tz: ZoneInfo,
    reject_past_time: bool = True,
) -> ContextNote:
    """Single source of truth for validating, computing TTL, and persisting a `ContextNote`."""
    cleaned_summary = summary.strip()
    if not cleaned_summary:
        msg = "summary is required"
        raise ValueError(msg)
    if reject_past_time:
        past_err = validate_note_not_in_past(
            event_date=event_date,
            event_time=event_time,
            now_local=now_local,
        )
        if past_err is not None:
            raise NotePastTimeError(past_err)
    expires_at = compute_note_expires_at(
        event_date=event_date,
        now_local=now_local,
        tz=tz,
    )
    return await SunshineRepository(session).create_note(
        author_telegram_id=author_telegram_id,
        raw_text=raw_text.strip() or cleaned_summary,
        summary=cleaned_summary,
        event_date=event_date,
        event_time=event_time,
        expires_at=expires_at,
    )


class NoteService:
    """Parses and persists structured admin context notes via OpenWebUI."""

    def __init__(
        self,
        *,
        llm_client: OpenWebUiClient,
        prompt_loader: PromptLoader,
        settings: Settings,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_loader
        self._settings = settings

    async def create_note_from_text(
        self,
        *,
        session: AsyncSession,
        author_telegram_id: int,
        raw_text: str,
    ) -> ContextNote:
        """Parses `raw_text` with the LLM and persists a `ContextNote`."""
        cleaned = raw_text.strip()
        local_now = datetime.now(tz=self._settings.tz)
        system_prompt = await self._prompts.read(_NOTE_PROMPT_NAME)

        messages: list[ChatMessage] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Текущая дата и время ({self._settings.app.timezone}): "
                    f"{local_now.strftime('%Y-%m-%d %H:%M (%A)')}\n"
                    f"Заметка администратора: {cleaned}"
                ),
            },
        ]
        reply = await self._llm.complete(messages, tools=_NOTE_TOOLS)

        summary: str | None = None
        event_date: date | None = None
        event_time: time | None = None
        for call in reply.tool_calls:
            if call.name == "save_note":
                raw_summary = call.arguments.get("summary")
                if isinstance(raw_summary, str) and raw_summary.strip():
                    summary = raw_summary.strip()
                event_date = parse_iso_date(call.arguments.get("event_date"))
                event_time = parse_iso_time(call.arguments.get("event_time"))
                break

        if summary is None:
            msg = "LLM did not invoke `save_note` with a valid non-empty summary"
            raise LlmClientError(msg)

        return await create_structured_note(
            session=session,
            author_telegram_id=author_telegram_id,
            raw_text=cleaned,
            summary=summary,
            event_date=event_date,
            event_time=event_time,
            now_local=local_now,
            tz=self._settings.tz,
            reject_past_time=False,
        )
