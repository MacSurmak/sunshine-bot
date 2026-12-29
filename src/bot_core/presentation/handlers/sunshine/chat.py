"""Natural-language chat agent turn handler and weather card relay.

Responsibility:
    Presentation handlers for sunshine-bot `chat` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `chat` handlers to this module.
"""


from __future__ import annotations

import html

from aiogram import F
from aiogram.filters import StateFilter
from aiogram.types import Message
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.chat_agent import ChatAgentService
from bot_core.application.chat_coordinator import ChatCoordinator
from bot_core.config.settings import Settings
from bot_core.domain.formatting import (
    markdown_to_telegram_html,
)
from bot_core.domain.models import User
from bot_core.infrastructure.clients.llm import LlmClientError
from bot_core.presentation.handlers.sunshine.common import (
    format_weather_card,
    router,
    typing_while_busy,
)
from bot_core.presentation.keyboards.common_kb import back_to_main_kb
from bot_core.presentation.keyboards.sunshine_kb import (
    weather_card_kb,
    weather_pick_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder


async def _execute_chat_turn(
    *,
    message: Message,
    text: str,
    turn_epoch: int,
    session: AsyncSession,
    settings: Settings,
    user: User,
    chat_agent: ChatAgentService,
    responder: Responder,
    chat_coordinator: ChatCoordinator | None,
) -> None:
    try:
        async with typing_while_busy(message):
            reply = await chat_agent.handle_message(
                text=text,
                user=user,
                session=session,
                lang=responder.lang,
            )
    except LlmClientError as exc:
        logger.warning("Chat agent LLM call failed: {}", exc)
        if chat_coordinator is None or chat_coordinator.is_epoch_current(user.telegram_id, turn_epoch):
            await responder.show_screen(
                responder.l10n.sunshine.chat_agent_error,
                reply_markup=back_to_main_kb(responder.l10n),
                force_new=True,
            )
        return

    stale = chat_coordinator is not None and not chat_coordinator.is_epoch_current(
        user.telegram_id,
        turn_epoch,
    )
    if stale:
        if reply.mutated and reply.text:
            await responder.send_to(chat_id=user.telegram_id, text=markdown_to_telegram_html(reply.text))
        return

    if reply.city_options:
        await responder.show_screen(
            responder.l10n.sunshine.weather_pick_city.format(city=html.escape(text)),
            reply_markup=weather_pick_kb(responder.l10n, list(reply.city_options)),
            force_new=True,
        )
        return

    if reply.weather_snapshot is not None:
        await responder.send_card(
            format_weather_card(responder.l10n, reply.weather_snapshot),
            reply_markup=weather_card_kb(responder.l10n),
        )


    if reply.text:
        await responder.send_card(markdown_to_telegram_html(reply.text))


@router.message(StateFilter(None), F.text, ~F.text.startswith("/"))
async def msg_chat_agent(
    message: Message,
    *,
    session: AsyncSession,
    settings: Settings,
    user: User,
    chat_agent: ChatAgentService,
    responder: Responder,
    chat_coordinator: ChatCoordinator | None = None,
) -> None:
    """Routes free-text chat messages through the coordinated role-scoped LLM assistant."""
    text = (message.text if message.text is not None else "").strip()
    if not text:
        return

    if chat_coordinator is None:
        await _execute_chat_turn(
            message=message,
            text=text,
            turn_epoch=0,
            session=session,
            settings=settings,
            user=user,
            chat_agent=chat_agent,
            responder=responder,
            chat_coordinator=None,
        )
        return

    async def _run_turn(batched_text: str, turn_epoch: int) -> None:
        await _execute_chat_turn(
            message=message,
            text=batched_text,
            turn_epoch=turn_epoch,
            session=session,
            settings=settings,
            user=user,
            chat_agent=chat_agent,
            responder=responder,
            chat_coordinator=chat_coordinator,
        )

    await chat_coordinator.submit_message(
        chat_id=user.telegram_id,
        text=text,
        on_turn=_run_turn,
    )

