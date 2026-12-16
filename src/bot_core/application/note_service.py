"""LLM-assisted admin context note parser and persistence service.

Responsibility:
    Parses natural-language `/note <text>` commands (e.g. relative dates like
    "tomorrow at 14:30 thesis pre-defense") into structured `ContextNote` records
    via OpenWebUI tool calling (`save_note`), falling back safely to raw text if
    the LLM gateway is unreachable.

Invariants:
    - Relative dates are resolved strictly against the application timezone (`settings.tz`).
    - All `expires_at` timestamps are stored in UTC.
    - Never fails note creation when the LLM is offline (graceful raw-text fallback).

Dependencies:
    datetime, typing, loguru, sqlalchemy, bot_core.config.settings,
    bot_core.domain.sunshine, bot_core.infrastructure.*.

Extension Point:
    Extend `save_note` tool schema with priority or recurring-event fields in Phase 2.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from typing import Final

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.config.settings import Settings
from bot_core.domain.sunshine import ContextNote
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    OpenWebUiClient,
    ToolSchema,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository

_NOTE_SYSTEM_PROMPT: Final[str] = (
    "You extract a clean Russian summary and optional event date/time from an admin note "
    "meant to be injected into a girlfriend's morning digest. "
    "Resolve relative dates strictly using the provided current local date and time, "
    "then call `save_note`."
)

_NOTE_TOOLS: Final[list[ToolSchema]] = [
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
                        "description": "Concise, clear Russian summary of the event or note.",
                    },
                    "event_date": {
                        "type": ["string", "null"],
                        "description": "Event date in ISO format YYYY-MM-DD, or null if timeless.",
                    },
                    "event_time": {
                        "type": ["string", "null"],
                        "description": "Event local time in HH:MM (24h), or null if unspecified.",
                    },
                },
                "required": ["summary", "event_date", "event_time"],
                "additionalProperties": False,
            },
        },
    }
]


def _parse_optional_date(raw: object) -> date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _parse_optional_time(raw: object) -> time | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    try:
        return time.fromisoformat(cleaned)
    except ValueError:
        return None


class NoteService:
    """Parses and persists structured admin context notes via OpenWebUI."""

    def __init__(
        self,
        *,
        llm_client: OpenWebUiClient,
        settings: Settings,
    ) -> None:
        self._llm = llm_client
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

        summary = cleaned
        event_date: date | None = None
        event_time: time | None = None

        messages: list[ChatMessage] = [
            {"role": "system", "content": _NOTE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Current local datetime: {local_now.strftime('%Y-%m-%d %H:%M (%A)')}\n"
                    f"Note: {cleaned}"
                ),
            },
        ]
        try:
            response = await self._llm.complete(messages, tools=_NOTE_TOOLS)
            for call in response.tool_calls:
                if call.name == "save_note":
                    parsed_summary = call.arguments.get("summary")
                    if isinstance(parsed_summary, str) and parsed_summary.strip():
                        summary = parsed_summary.strip()
                    event_date = _parse_optional_date(call.arguments.get("event_date"))
                    event_time = _parse_optional_time(call.arguments.get("event_time"))
                    break
        except LlmClientError as exc:
            logger.warning("LLM note parsing failed, saving raw note: {}", exc)

        expires_at: datetime | None = None
        if event_date is not None:
            end_of_day = datetime.combine(
                event_date,
                time(hour=23, minute=59, second=59),
                tzinfo=self._settings.tz,
            )
            expires_at = end_of_day.astimezone(UTC)

        repo = SunshineRepository(session)
        return await repo.create_note(
            author_telegram_id=author_telegram_id,
            raw_text=cleaned,
            summary=summary,
            event_date=event_date,
            event_time=event_time,
            expires_at=expires_at,
        )
