"""Admin daily digest plan inspection and reroll handlers.

Responsibility:
    Presentation handlers for sunshine-bot `daily_plan` flows.

Invariants:
    - Zero hardcoded UI strings (strictly `responder.l10n`).
    - All screens rendered via `responder.show_screen(...)`.

Dependencies:
    aiogram, bot_core.application.*, bot_core.domain.*, bot_core.presentation.*.

Extension Point:
    Add new `daily_plan` handlers to this module.
"""


from __future__ import annotations

import html
from collections.abc import Awaitable, Callable
from datetime import datetime

from aiogram import F
from aiogram.types import CallbackQuery

from bot_core.application.chat_coordinator import ChatCoordinator
from bot_core.application.daily_planner import DailyPlan, DailyPlanStore
from bot_core.application.digest_service import DigestService
from bot_core.config.settings import Settings
from bot_core.domain.formatting import (
    format_russian_date,
)
from bot_core.domain.models import User
from bot_core.lexicon.schema import LexiconSchema
from bot_core.presentation.callbacks import (
    SunshineCb,
)
from bot_core.presentation.handlers.sunshine.common import (
    admin_router,
)
from bot_core.presentation.keyboards.sunshine_kb import (
    daily_plan_kb,
)
from bot_core.presentation.messaging.screen_manager import Responder


def _format_daily_plan_html(
    *,
    plan: DailyPlan,
    now_local: datetime,
    digest_service: DigestService,
    l10n: LexiconSchema,
    banner: str = "",
) -> str:
    date_label = format_russian_date(plan.plan_date)
    lines: list[str] = []
    if banner:
        lines.append(banner)
        lines.append("")
    lines.append(l10n.sunshine.daily_plan_title.format(date_label=html.escape(date_label)))
    if not plan.entries:
        lines.append("")
        lines.append(l10n.sunshine.daily_plan_empty)
        return "\n".join(lines)
    lines.append("")
    for entry in plan.entries:
        marker = "✅" if entry.run_at <= now_local else "⏳"
        mod_titles = ", ".join(digest_service.modifier_title(m) for m in entry.modifier_ids)
        lines.append(
            f"{marker} <b>{entry.run_at.strftime('%H:%M')}</b> — {html.escape(mod_titles)}"
        )
    return "\n".join(lines)


async def _render_daily_plan(
    *,
    settings: Settings,
    daily_plan_store: DailyPlanStore,
    digest_service: DigestService,
    responder: Responder,
    banner: str = "",
    force_new: bool = False,
) -> None:
    now_local = datetime.now(settings.tz)
    history = await digest_service.planner_history()
    registered_ids = frozenset(desc.id for desc in digest_service.registered_modifiers())
    plan = await daily_plan_store.get_or_create_plan(
        plan_date=now_local.date(),
        settings=settings.digest,
        registered_ids=registered_ids,
        recent_sets=history.recent_modifier_sets,
        modifier_multipliers=history.modifier_multipliers,
    )
    body = _format_daily_plan_html(
        plan=plan,
        now_local=now_local,
        digest_service=digest_service,
        l10n=responder.l10n,
        banner=banner,
    )
    await responder.show_screen(
        body,
        reply_markup=daily_plan_kb(responder.l10n),
        force_new=force_new,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "plan"))
async def cb_daily_plan(
    callback: CallbackQuery,
    *,
    settings: Settings,
    daily_plan_store: DailyPlanStore,
    digest_service: DigestService,
    responder: Responder,
) -> None:
    """Admin callback opening today's pre-planned digest schedule."""
    _ = callback
    await _render_daily_plan(
        settings=settings,
        daily_plan_store=daily_plan_store,
        digest_service=digest_service,
        responder=responder,
    )


@admin_router.callback_query(SunshineCb.filter(F.action == "plan_reroll"))
async def cb_daily_plan_reroll(
    callback: CallbackQuery,
    *,
    user: User,
    settings: Settings,
    reroll_plan_cb: Callable[[], Awaitable[DailyPlan]],
    digest_service: DigestService,
    responder: Responder,
    chat_coordinator: ChatCoordinator | None = None,
) -> None:
    """Admin callback re-rolling remaining future digests for today."""
    _ = callback
    if chat_coordinator is not None and chat_coordinator.is_heavy_busy(user.telegram_id):
        return
    plan = await reroll_plan_cb()
    now_local = datetime.now(settings.tz)
    body = _format_daily_plan_html(
        plan=plan,
        now_local=now_local,
        digest_service=digest_service,
        l10n=responder.l10n,
        banner=responder.l10n.sunshine.daily_plan_rerolled,
    )
    await responder.show_screen(
        body,
        reply_markup=daily_plan_kb(responder.l10n),
    )


