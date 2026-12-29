"""Admin interactive test-digest modifier checklist and runner handlers.

Responsibility:
    Presentation handlers for sunshine-bot `test_builder` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `test_builder` handlers to this module.
"""


from __future__ import annotations

import html
import time
from collections.abc import Sequence
from typing import Final

from aiogram import F
from aiogram.exceptions import TelegramAPIError
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError

from bot_core.application.chat_coordinator import ChatCoordinator
from bot_core.application.digest_service import DigestService
from bot_core.application.digest_trace import build_progress_body, format_admin_trace_html
from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import (
    JsonValue,
)
from bot_core.domain.models import User
from bot_core.presentation.callbacks import (
    SunshineCb,
    TestBuilderCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    admin_router,
)
from bot_core.presentation.keyboards.sunshine_kb import (
    test_builder_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder

_TEST_BUILDER_KEY: Final[str] = "test_builder_selected"

async def _edit_or_send_profiling(
    *,
    status_msg: Message | None,
    responder: Responder,
    chat_id: int,
    final_body: str,
) -> None:
    """Preserves the live profiling trace permanently in place (falling back to a notice)."""
    if status_msg is not None:
        try:
            await status_msg.edit_text(final_body)
            return
        except TelegramAPIError as exc:
            logger.debug("Final profiling edit skipped: {}", exc)
    await responder.send_to(chat_id=chat_id, text=final_body)


async def _report_test_digest_failure(
    *,
    exc: BaseException,
    context_label: str,
    status_msg: Message | None,
    responder: Responder,
    chat_id: int,
    progress_lines: list[str],
) -> None:
    logger.exception(context_label)
    failed_headline = responder.l10n.sunshine.test_digest_failed.format(
        error=html.escape(str(exc)),
    )
    await _edit_or_send_profiling(
        status_msg=status_msg,
        responder=responder,
        chat_id=chat_id,
        final_body=build_progress_body(failed_headline, progress_lines),
    )


async def run_admin_test_digest(
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
    modifier_ids: Sequence[str] | None = None,
) -> None:
    """Generates and sends a dry-run test digest to the admin with a full agent trace."""
    started_at = time.monotonic()
    header = responder.l10n.sunshine.test_digest_generating
    status_msg = await responder.send_to(chat_id=user.telegram_id, text=header)
    progress_lines: list[str] = []

    async def _on_progress(stage: str) -> None:
        elapsed = int(time.monotonic() - started_at)
        progress_lines.append(
            responder.l10n.sunshine.progress_line.format(
                elapsed_sec=elapsed,
                stage=html.escape(stage),
            )
        )
        if status_msg is None:
            return
        body = build_progress_body(header, progress_lines)
        try:
            await status_msg.edit_text(body)
        except TelegramAPIError as exc:
            logger.debug("Progress edit skipped: {}", exc)

    try:
        result = await digest_service.generate_test_digest(
            user.telegram_id,
            modifier_ids=modifier_ids,
            on_progress=_on_progress,
        )
    except (BotCoreError, SQLAlchemyError) as exc:
        await _report_test_digest_failure(
            exc=exc,
            context_label="Manual test digest failed",
            status_msg=status_msg,
            responder=responder,
            chat_id=user.telegram_id,
            progress_lines=progress_lines,
        )
        return
    except (TelegramAPIError, OSError) as exc:
        await _report_test_digest_failure(
            exc=exc,
            context_label="Manual test digest delivery failed",
            status_msg=status_msg,
            responder=responder,
            chat_id=user.telegram_id,
            progress_lines=progress_lines,
        )
        return
    except ValueError as exc:
        await _report_test_digest_failure(
            exc=exc,
            context_label="Manual test digest input failed",
            status_msg=status_msg,
            responder=responder,
            chat_id=user.telegram_id,
            progress_lines=progress_lines,
        )
        return

    final_trace = format_admin_trace_html(
        l10n=responder.l10n,
        slot_label=result.slot_label,
        is_test=True,
        base_word=result.base_word,
        display_word=result.display_word,
        word_source=result.word_source,
        trace=result.trace,
        slot_time_label=result.slot_time_label,
    )
    await _edit_or_send_profiling(
        status_msg=status_msg,
        responder=responder,
        chat_id=user.telegram_id,
        final_body=final_trace,
    )



async def _load_builder_selection(
    state: FSMContext,
    digest_service: DigestService,
) -> frozenset[str]:
    """Reads admin test-builder modifier selection from Redis FSM or initializes defaults."""
    descriptors = digest_service.registered_modifiers()
    valid_ids = {desc.id for desc in descriptors}
    data = await state.get_data()
    raw: JsonValue = data.get(_TEST_BUILDER_KEY)
    if isinstance(raw, list):
        selected = frozenset(item for item in raw if isinstance(item, str) and item in valid_ids)
        return selected
    defaults = frozenset(digest_service.default_test_modifier_ids())
    await state.update_data({_TEST_BUILDER_KEY: sorted(defaults)})
    return defaults


async def _render_test_builder(
    *,
    state: FSMContext,
    digest_service: DigestService,
    responder: Responder,
    force_new: bool = False,
    banner: str | None = None,
) -> None:
    """Renders the dynamic modifier checklist keyboard for admin dry-run tests."""
    selected = await _load_builder_selection(state, digest_service)
    descriptors = digest_service.registered_modifiers()
    title = responder.l10n.sunshine.test_builder_title
    body = f"{banner}\n\n{title}" if banner else title
    await responder.show_screen(
        body,
        reply_markup=test_builder_kb(
            responder.l10n,
            descriptors=descriptors,
            selected_ids=selected,
        ),
        force_new=force_new,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "test_digest"))
async def cb_test_digest_builder(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin callback opening the dynamic modifier checklist in place."""
    _ = callback
    await _render_test_builder(
        state=state,
        digest_service=digest_service,
        responder=responder,
    )


@admin_router.callback_query(TestBuilderCb.filter(F.action == "toggle"))
async def cb_test_builder_toggle(
    callback: CallbackQuery,
    callback_data: TestBuilderCb,
    state: FSMContext,
    *,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Toggles a single modifier checkbox in Redis FSM and updates the checklist in place."""
    _ = callback

    valid_ids = {desc.id for desc in digest_service.registered_modifiers()}
    current = set(await _load_builder_selection(state, digest_service))
    mod_id = callback_data.value
    if mod_id in valid_ids:
        if mod_id in current:
            current.remove(mod_id)
        else:
            current.add(mod_id)
        await state.update_data({_TEST_BUILDER_KEY: sorted(current)})

    await _render_test_builder(
        state=state,
        digest_service=digest_service,
        responder=responder,
    )


@admin_router.callback_query(TestBuilderCb.filter(F.action == "run"))
async def cb_test_builder_run(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
    chat_coordinator: ChatCoordinator | None = None,
) -> None:
    """Runs a dry-run test digest using the admin's checked modifier subset."""
    _ = callback

    selected = await _load_builder_selection(state, digest_service)
    if not selected:
        await _render_test_builder(
            state=state,
            digest_service=digest_service,
            responder=responder,
            banner=responder.l10n.sunshine.test_builder_empty_error,
        )
        return

    ordered = tuple(
        desc.id
        for desc in digest_service.registered_modifiers()
        if desc.id in selected
    )
    if chat_coordinator is None:
        await run_admin_test_digest(
            user=user,
            digest_service=digest_service,
            responder=responder,
            modifier_ids=ordered,
        )
        return
    async with chat_coordinator.heavy_guard(user.telegram_id) as acquired:
        if not acquired:
            return
        await run_admin_test_digest(
            user=user,
            digest_service=digest_service,
            responder=responder,
            modifier_ids=ordered,
        )


@admin_router.callback_query(TestBuilderCb.filter(F.action == "random"))
async def cb_test_builder_random(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    user: User,
    digest_service: DigestService,
    responder: Responder,
    chat_coordinator: ChatCoordinator | None = None,
) -> None:
    """Picks a random valid modifier combination and runs a dry-run test digest."""
    _ = callback

    random_ids = digest_service.pick_random_test_modifier_ids()
    await state.update_data({_TEST_BUILDER_KEY: sorted(random_ids)})
    if chat_coordinator is None:
        await run_admin_test_digest(
            user=user,
            digest_service=digest_service,
            responder=responder,
            modifier_ids=random_ids,
        )
        return
    async with chat_coordinator.heavy_guard(user.telegram_id) as acquired:
        if not acquired:
            return
        await run_admin_test_digest(
            user=user,
            digest_service=digest_service,
            responder=responder,
            modifier_ids=random_ids,
        )


