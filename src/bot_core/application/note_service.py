"""LLM-assisted admin context note parser and persistence service.

Responsibility:
    Parses natural-language `/note <text>` commands (e.g. relative dates like
    "tomorrow at 14:30 thesis pre-defense") into structured `ContextNote` records
    via OpenWebUI tool calling (`save_note`), loading its Russian system prompt
    from `prompts/note_parser.md` and failing fast on LLM or contract errors.

Invariants:
    - Relative dates are resolved strictly against the application timezone (`settings.tz`).
    - All `expires_at` timestamps are stored in UTC; undated notes receive a finite
      3-day TTL so they never loop indefinitely in digests.
    - System prompt is loaded externally via `PromptLoader` (never hardcoded in Python)
      and fails fast with `PromptLoadError` if missing or unreadable.
    - Zero silent fallback: raises `LlmClientError` if the LLM is unreachable or
      fails to invoke `save_note` with a valid summary.

Dependencies:
    datetime, typing, sqlalchemy, bot_core.config.settings,
    bot_core.domain.sunshine, bot_core.infrastructure.*.

Extension Point:
    Extend `save_note` tool schema with priority or recurring-event fields.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.config.settings import Settings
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
_UNDATED_NOTE_TTL_DAYS: Final[int] = 3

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


def _parse_optional_date(raw: JsonValue) -> date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _parse_optional_time(raw: JsonValue) -> time | None:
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
                event_date = _parse_optional_date(call.arguments.get("event_date"))
                event_time = _parse_optional_time(call.arguments.get("event_time"))
                break

        if summary is None:
            msg = "LLM did not invoke `save_note` with a valid non-empty summary"
            raise LlmClientError(msg)

        if event_date is not None:
            end_of_day_local = datetime.combine(
                event_date,
                time(23, 59, 59),
                tzinfo=self._settings.tz,
            )
            expires_at = end_of_day_local.astimezone(UTC)
        else:
            expires_at = local_now.astimezone(UTC) + timedelta(days=_UNDATED_NOTE_TTL_DAYS)

        repo = SunshineRepository(session)
        return await repo.create_note(
            author_telegram_id=author_telegram_id,
            raw_text=cleaned,
            summary=summary,
            event_date=event_date,
            event_time=event_time,
            expires_at=expires_at,
        )
