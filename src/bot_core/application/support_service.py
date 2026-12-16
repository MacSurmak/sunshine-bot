"""On-demand warm daytime support message service backed by OpenWebUI.

Responsibility:
    Generates short, genuine Russian encouragement messages when the user taps
    the daytime Support button, optionally incorporating active `ContextNote` items.

Invariants:
    - Never overrides OpenWebUI model generation parameters.
    - Strips any accidental RAG citation markers.
    - Raises `LlmClientError` cleanly on outage so the presentation layer falls back
      to the localized static support message.

Dependencies:
    typing, bot_core.domain.sunshine, bot_core.infrastructure.clients.llm,
    bot_core.application.digest_service.

Extension Point:
    Add optional mood presets or favorite nickname injection in Phase 2.
"""

from __future__ import annotations

from typing import Final

from bot_core.application.digest_service import strip_rag_citations
from bot_core.domain.sunshine import ContextNote
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    OpenWebUiClient,
)

_SUPPORT_SYSTEM_PROMPT: Final[str] = (
    "Write a short, sincere, warm message of emotional support in Russian (2 to 4 sentences) "
    "for the user's girlfriend when she taps 'Cheer me up' during the day. "
    "Be natural, gentle, and grounded — no toxic positivity, no clichés, no English words, "
    "no markdown. Allowed Telegram HTML tags only: `<b>`, `<i>`."
)


class SupportService:
    """Generates warm on-demand support messages via OpenWebUI."""

    def __init__(self, *, llm_client: OpenWebUiClient) -> None:
        self._llm = llm_client

    async def generate_support_message(
        self,
        *,
        active_notes: list[ContextNote],
    ) -> str:
        """Calls OpenWebUI for a short supportive message and returns sanitized HTML."""
        context_lines = [
            "Please write a warm daytime encouragement message right now."
        ]
        if active_notes:
            context_lines.append("Optional context about what is on her plate right now:")
            for note in active_notes[:3]:
                context_lines.append(f"- {note.summary}")

        messages: list[ChatMessage] = [
            {"role": "system", "content": _SUPPORT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(context_lines)},
        ]
        response = await self._llm.complete(messages)
        cleaned = strip_rag_citations(response.content)
        if not cleaned:
            msg = "OpenWebUI returned empty support message"
            raise LlmClientError(msg)
        return cleaned
