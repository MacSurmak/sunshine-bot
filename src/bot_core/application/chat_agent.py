"""Natural-language LLM chat assistant with role-scoped tool calling and short-term Redis memory.

Responsibility:
    Handles free-text Telegram messages (outside active FSM flows) by routing
    requests through OpenWebUI function calling:
    - All users: weather lookups, saved places (read-only).
    - Administrators: unified word ratings (instant DB save + background OOV embedding),
      pinned nickname overrides, full note CRUD
      (`list_notes`, `add_note`, `update_note`, `delete_note`) with past-time guard,
      and daily plan inspection/reroll.
    Maintains a bounded short-term Redis conversation buffer (`ChatHistoryStore`)
    so follow-up clarifications operate on recent context rather than amnesia.

Invariants:
    - Zero slash-command parsing; natural Russian language + tool calling only.
    - Non-admin users never receive admin tool schemas and cannot invoke them.
    - `add_note` and `update_note` reuse SSOT date/time/TTL/past-time logic from `note_service`.
    - Strictly typed (`JsonValue`, zero `Any`, zero `object`).
    - Bounded tool loop (`_MAX_TOOL_STEPS`) to prevent runaway LLM calls.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from types import MappingProxyType
from typing import Final

from loguru import logger
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.chat_tools import build_admin_tools, build_user_tools
from bot_core.application.daily_planner import DailyPlan, DailyPlanStore
from bot_core.application.note_service import (
    NotePastTimeError,
    compute_note_expires_at,
    create_structured_note,
    parse_iso_date,
    parse_iso_time,
    validate_note_not_in_past,
)
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.application.word_overrides import (
    WordEmbedWorker,
    add_word_overrides,
    normalize_words,
)
from bot_core.config.settings import Settings
from bot_core.domain.formatting import WEEKDAYS_RU, JsonValue, format_russian_date
from bot_core.domain.models import User
from bot_core.domain.sunshine import REACTION_LABEL, WordOverrideStatus
from bot_core.infrastructure.clients.embedder import EmbedderClient
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    OpenWebUiClient,
)
from bot_core.infrastructure.clients.openweather import (
    GeoCandidate,
    OpenWeatherClient,
    WeatherClientError,
    WeatherNotFoundError,
    WeatherSnapshot,
    resolve_city_candidates,
)
from bot_core.infrastructure.db.repos.sunshine_repo import SunshineRepository
from bot_core.infrastructure.nicknames.sampler import NicknameSpaceStore
from bot_core.infrastructure.prompts.loader import PromptLoader

_PROMPT_NAME: Final[str] = "chat_agent"
_MAX_TOOL_STEPS: Final[int] = 6
_HISTORY_KEY_PREFIX: Final[str] = "sunshine:chat_history:"
_HISTORY_TTL_SEC: Final[int] = 15 * 60
_HISTORY_MAX_MESSAGES: Final[int] = 8
_MUTATING_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "add_words",
        "delete_word_override",
        "pin_nickname",
        "clear_pinned_nickname",
        "add_note",
        "update_note",
        "delete_note",
        "reroll_daily_plan",
        "edit_daily_plan",
    }
)

type RerollPlanCallback = Callable[[], Awaitable[DailyPlan | None]]
type SyncPlanCallback = Callable[[DailyPlan], Awaitable[None]]


@dataclass(frozen=True)
class ChatAgentReply:
    """Structured outcome of a natural-language chat turn."""

    text: str
    weather_snapshot: WeatherSnapshot | None = None
    city_options: tuple[GeoCandidate, ...] = ()
    mutated: bool = False


class ChatHistoryStore:
    """Short-term per-user Redis conversation history for multi-turn follow-ups."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    def _key(self, user_id: int) -> str:
        return f"{_HISTORY_KEY_PREFIX}{user_id}"

    async def load(self, user_id: int) -> list[ChatMessage]:
        """Loads recent user/assistant turns for `user_id`."""
        raw = await self._redis.get(self._key(user_id))
        if not raw:
            return []
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        try:
            parsed: JsonValue = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        messages: list[ChatMessage] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        return messages[-_HISTORY_MAX_MESSAGES:]

    async def append_turn(
        self,
        *,
        user_id: int,
        user_text: str,
        assistant_text: str,
        tool_summaries: list[str],
    ) -> None:
        """Appends one user+assistant exchange (with compact tool summary) and refreshes TTL."""
        history = await self.load(user_id)
        history.append({"role": "user", "content": user_text})
        stored_reply = assistant_text.strip()
        if tool_summaries:
            trace = "; ".join(tool_summaries)
            stored_reply = f"{stored_reply}\n[Выполненные действия: {trace}]" if stored_reply else f"[Выполненные действия: {trace}]"
        if stored_reply:
            history.append({"role": "assistant", "content": stored_reply})
        trimmed = history[-_HISTORY_MAX_MESSAGES:]
        await self._redis.set(
            self._key(user_id),
            json.dumps(trimmed, ensure_ascii=False),
            ex=_HISTORY_TTL_SEC,
        )

    async def clear(self, user_id: int) -> None:
        """Clears conversation history for `user_id` (e.g. on `/start`)."""
        await self._redis.delete(self._key(user_id))


class _TurnArtifacts:
    """Mutable side-effect collector for rich Telegram UI actions during one chat turn."""

    def __init__(self) -> None:
        self.weather_snapshot: WeatherSnapshot | None = None
        self.city_options: tuple[GeoCandidate, ...] = ()
        self.mutated: bool = False
        self.tool_summaries: list[str] = []


def _format_tool_summary(name: str, result: dict[str, JsonValue]) -> str:
    status = result.get("status")
    if status is None:
        err = result.get("error")
        return f"{name}->err:{err}" if err is not None else name
    if name in ("add_note", "update_note", "delete_note"):
        note_id = result.get("note_id")
        ev_date = result.get("event_date")
        ev_time = result.get("event_time")
        return f"{name}(#{note_id}, {ev_date} {ev_time})"
    if name == "pin_nickname":
        return f"pin_nickname({result.get('word')}, scope={result.get('scope') or result.get('date')})"
    if name == "add_words":
        return f"add_words({result.get('added')}, {result.get('embed_status')})"
    return f"{name}({status})"


class ChatAgentService:
    """Routes free-text Telegram messages through role-scoped LLM tool calling."""

    def __init__(
        self,
        *,
        llm_client: OpenWebUiClient,
        prompt_loader: PromptLoader,
        openweather_client: OpenWeatherClient,
        settings: Settings,
        nickname_space_store: NicknameSpaceStore | None = None,
        embedder_client: EmbedderClient | None = None,
        embed_worker: WordEmbedWorker | None = None,
        pinned_store: PinnedNicknameStore | None = None,
        daily_plan_store: DailyPlanStore | None = None,
        reroll_plan_cb: RerollPlanCallback | None = None,
        sync_plan_cb: SyncPlanCallback | None = None,
        registered_modifier_ids: frozenset[str] = frozenset(),
        modifier_titles: Mapping[str, str] = MappingProxyType({}),
        redis_client: Redis | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_loader
        self._weather = openweather_client
        self._settings = settings
        self._space_store = nickname_space_store
        self._embedder = embedder_client
        self._embed_worker = embed_worker
        self._pinned = pinned_store
        self._plan_store = daily_plan_store
        self._reroll_cb = reroll_plan_cb
        self._sync_plan_cb = sync_plan_cb
        self._registered_modifiers = registered_modifier_ids
        self._modifier_titles: Mapping[str, str] = dict(modifier_titles)
        self._history: ChatHistoryStore | None = (
            ChatHistoryStore(redis_client) if redis_client is not None else None
        )

    async def clear_history(self, user_id: int) -> None:
        """Clears short-term dialog history for `user_id`."""
        if self._history is not None:
            await self._history.clear(user_id)

    async def handle_message(
        self,
        *,
        text: str,
        user: User,
        session: AsyncSession,
        lang: str,
    ) -> ChatAgentReply:
        """Processes a user message and returns a reply plus optional native UI artifacts."""
        now_local = datetime.now(self._settings.tz)
        system_prompt = await self._prompts.read(_PROMPT_NAME)
        role_label = "администратор" if user.is_admin else "пользователь"
        weekday_ru = WEEKDAYS_RU[now_local.weekday()]
        context_header = (
            f"Текущая дата и время: {now_local.strftime('%Y-%m-%d %H:%M')} "
            f"({format_russian_date(now_local.date())}, {weekday_ru}, {self._settings.app.timezone}).\n"
            f"Роль собеседника: {role_label}."
        )
        tools = build_user_tools()
        if user.is_admin:
            tools.extend(build_admin_tools())

        prior_history = (
            await self._history.load(user.telegram_id)
            if self._history is not None
            else []
        )
        messages: list[ChatMessage] = [
            {"role": "system", "content": f"{system_prompt}\n\n{context_header}"},
            *prior_history,
            {"role": "user", "content": text},
        ]
        artifacts = _TurnArtifacts()

        final_text = ""
        for _ in range(_MAX_TOOL_STEPS):
            response = await self._llm.complete(messages=messages, tools=tools)
            if not response.tool_calls:
                final_text = response.content.strip()
                break

            assistant_msg: ChatMessage = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.raw_arguments},
                    }
                    for tc in response.tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in response.tool_calls:
                result = await self._dispatch_tool(
                    name=tc.name,
                    args=tc.arguments,
                    user=user,
                    session=session,
                    lang=lang,
                    now_local=now_local,
                    artifacts=artifacts,
                )
                if tc.name in _MUTATING_TOOLS and result.get("status") in ("ok", "deleted"):
                    artifacts.mutated = True
                artifacts.tool_summaries.append(_format_tool_summary(tc.name, result))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        else:
            final = await self._llm.complete(messages=messages)
            final_text = final.content.strip()

        if self._history is not None:
            await self._history.append_turn(
                user_id=user.telegram_id,
                user_text=text,
                assistant_text=final_text,
                tool_summaries=artifacts.tool_summaries,
            )

        return ChatAgentReply(
            text=final_text,
            weather_snapshot=artifacts.weather_snapshot,
            city_options=artifacts.city_options,
            mutated=artifacts.mutated,
        )

    async def _dispatch_tool(
        self,
        *,
        name: str,
        args: dict[str, JsonValue],
        user: User,
        session: AsyncSession,
        lang: str,
        now_local: datetime,
        artifacts: _TurnArtifacts,
    ) -> dict[str, JsonValue]:
        user_handlers: dict[str, Callable[[], Awaitable[dict[str, JsonValue]]]] = {
            "get_weather": lambda: self._tool_get_weather(args=args, lang=lang, artifacts=artifacts),
            "list_saved_places": lambda: self._tool_list_places(session=session),
        }
        if name in user_handlers:
            return await user_handlers[name]()
        if not user.is_admin:
            return {"error": "admin_only"}
        today = now_local.date()
        admin_handlers: dict[str, Callable[[], Awaitable[dict[str, JsonValue]]]] = {
            "add_words": lambda: self._tool_add_words(args=args, user=user, session=session),
            "delete_word_override": lambda: self._tool_delete_word_override(args=args, session=session),
            "list_word_overrides": lambda: self._tool_list_word_overrides(session=session),
            "pin_nickname": lambda: self._tool_pin_nickname(args=args, today=today),
            "clear_pinned_nickname": lambda: self._tool_clear_pinned(args=args, today=today),
            "get_pinned_nicknames": lambda: self._tool_get_pinned(today=today),
            "add_note": lambda: self._tool_add_note(
                args=args, user=user, session=session, now_local=now_local
            ),
            "update_note": lambda: self._tool_update_note(
                args=args, session=session, now_local=now_local
            ),
            "list_notes": lambda: self._tool_list_notes(session=session),
            "delete_note": lambda: self._tool_delete_note(args=args, session=session),
            "get_daily_plan": lambda: self._tool_get_plan(today=today),
            "reroll_daily_plan": self._tool_reroll_plan,
            "edit_daily_plan": lambda: self._tool_edit_plan(args=args, now_local=now_local),
            "list_recent_digests": lambda: self._tool_list_recent_digests(args=args, session=session),
        }
        handler = admin_handlers.get(name)
        if handler is None:
            return {"error": f"unknown_tool:{name}"}
        return await handler()

    async def _tool_get_weather(
        self,
        *,
        args: dict[str, JsonValue],
        lang: str,
        artifacts: _TurnArtifacts,
    ) -> dict[str, JsonValue]:
        city = str(args.get("city", "")).strip()
        if not city:
            return {"error": "city is required"}
        try:
            candidates = await self._weather.geocode_city(city, lang=lang)
            winner, options = resolve_city_candidates(city, candidates)
            if options:
                artifacts.city_options = tuple(options)
                return {
                    "status": "ambiguous",
                    "options": [opt.display_label() for opt in options],
                }
            if winner is not None:
                snap = await self._weather.get_by_coords(
                    lat=winner.lat,
                    lon=winner.lon,
                    label=winner.name,
                    lang=lang,
                )
            else:
                snap = await self._weather.get_by_city(city, lang=lang)
        except WeatherNotFoundError:
            return {"error": "city_not_found", "city": city}
        except WeatherClientError as exc:
            logger.warning("Chat agent weather lookup failed for '{}': {}", city, exc)
            return {"error": "weather_unavailable"}

        artifacts.weather_snapshot = snap
        return {
            "status": "ok",
            "city": snap.city_name,
            "temp_c": round(snap.temp_c, 1),
            "feels_like_c": round(snap.feels_like_c, 1),
            "description": snap.description,
        }

    async def _tool_list_places(self, *, session: AsyncSession) -> dict[str, JsonValue]:
        places = await SunshineRepository(session).list_places()
        items: list[JsonValue] = [
            {"name": p.name, "is_current": p.is_current} for p in places
        ]
        return {"places": items}

    async def _tool_add_words(
        self,
        *,
        args: dict[str, JsonValue],
        user: User,
        session: AsyncSession,
    ) -> dict[str, JsonValue]:
        raw_words = args.get("words")
        if not isinstance(raw_words, list):
            return {"error": "words list is required"}
        words = normalize_words([item for item in raw_words if isinstance(item, str)])
        if not words:
            return {"error": "words list is empty"}
        raw_status = args.get("status", WordOverrideStatus.FAVORITE.value)
        if raw_status == WordOverrideStatus.FAVORITE.value:
            word_status = WordOverrideStatus.FAVORITE
        elif raw_status == WordOverrideStatus.BLOCKED.value:
            word_status = WordOverrideStatus.BLOCKED
        else:
            return {"error": "status must be 'favorite' or 'blocked'"}
        raw_genders = args.get("genders")
        genders: dict[str, str] | None = (
            {
                k: v
                for k, v in raw_genders.items()
                if isinstance(v, str)
            }
            if isinstance(raw_genders, dict)
            else None
        )

        result = await add_word_overrides(
            words=words,
            status=word_status,
            session=session,
            space_store=self._space_store,
            embed_worker=self._embed_worker,
            embedder=self._embedder,
            notify_chat_id=user.telegram_id,
            genders=genders,
        )
        payload: dict[str, JsonValue] = {
            "status": "ok",
            "added": list(result.added),
            "word_status": result.status.value,
            "queued_for_embed": list(result.queued_for_embed),
            "already_in_space": list(result.already_in_space),
            "embedded_count": result.embedded_count,
            "embed_status": result.embed_status,
        }
        if result.embed_error is not None:
            payload["embed_error"] = result.embed_error
        return payload

    async def _tool_delete_word_override(
        self,
        *,
        args: dict[str, JsonValue],
        session: AsyncSession,
    ) -> dict[str, JsonValue]:
        word = str(args.get("word", "")).strip()
        if not word:
            return {"error": "word is required"}
        deleted = await SunshineRepository(session).delete_word_override(word)
        await session.commit()
        return {"status": "deleted" if deleted else "not_found", "word": word}

    async def _tool_list_word_overrides(self, *, session: AsyncSession) -> dict[str, JsonValue]:
        items = await SunshineRepository(session).list_word_overrides()
        vocab: Mapping[str, int] = (
            self._space_store.space.word_to_index if self._space_store is not None else {}
        )
        pending: frozenset[str] = (
            self._embed_worker.pending_lemmas()
            if self._embed_worker is not None
            else frozenset()
        )
        payload: list[JsonValue] = [
            {
                "word": item.word,
                "status": item.status,
                "gender": item.gender,
                "has_vector": item.lemma in vocab,
                "vector_pending": item.lemma in pending,
            }
            for item in items
        ]
        return {"count": len(items), "word_overrides": payload}

    async def _tool_pin_nickname(
        self,
        *,
        args: dict[str, JsonValue],
        today: date,
    ) -> dict[str, JsonValue]:
        if self._pinned is None:
            return {"error": "pinned_store_unavailable"}
        word = str(args.get("word", "")).strip()
        scope = str(args.get("scope", "")).strip()
        if not word:
            return {"error": "word is required"}

        canonical_word = word.lower()
        if scope == "next":
            saved = await self._pinned.pin_next(canonical_word)
            return {"status": "ok", "word": saved, "scope": "next"}
        scope_dates: dict[str, date | None] = {
            "today": today,
            "tomorrow": today + timedelta(days=1),
            "date": parse_iso_date(args.get("target_date")),
        }
        target = scope_dates.get(scope)
        if target is None:
            return {"error": f"invalid scope or target_date: {scope}"}
        saved = await self._pinned.pin_for_date(target, canonical_word)
        return {"status": "ok", "word": saved, "date": target.isoformat()}

    async def _tool_clear_pinned(
        self,
        *,
        args: dict[str, JsonValue],
        today: date,
    ) -> dict[str, JsonValue]:
        if self._pinned is None:
            return {"error": "pinned_store_unavailable"}
        scope = str(args.get("scope", "all")).strip()
        target = parse_iso_date(args.get("target_date"))
        removed = await self._pinned.clear(scope=scope, today=today, target_date=target)
        return {"status": "ok", "removed_count": removed}

    async def _tool_get_pinned(self, *, today: date) -> dict[str, JsonValue]:
        if self._pinned is None:
            return {"pins": {}}
        summary = await self._pinned.get_summary(today)
        pins: dict[str, JsonValue] = dict(summary)
        return {"pins": pins}

    async def _tool_add_note(
        self,
        *,
        args: dict[str, JsonValue],
        user: User,
        session: AsyncSession,
        now_local: datetime,
    ) -> dict[str, JsonValue]:
        summary = str(args.get("summary", "")).strip()
        if not summary:
            return {"error": "summary is required"}
        event_date = parse_iso_date(args.get("event_date"))
        event_time = parse_iso_time(args.get("event_time"))
        try:
            note = await create_structured_note(
                session=session,
                author_telegram_id=user.telegram_id,
                raw_text=summary,
                summary=summary,
                event_date=event_date,
                event_time=event_time,
                now_local=now_local,
                tz=self._settings.tz,
                reject_past_time=True,
            )
        except NotePastTimeError as exc:
            return {"error": "time_in_past", "detail": str(exc)}
        await session.commit()
        return {
            "status": "ok",
            "note_id": note.id,
            "summary": note.summary,
            "event_date": event_date.isoformat() if event_date is not None else None,
            "event_time": event_time.strftime("%H:%M") if event_time is not None else None,
        }

    async def _tool_update_note(
        self,
        *,
        args: dict[str, JsonValue],
        session: AsyncSession,
        now_local: datetime,
    ) -> dict[str, JsonValue]:
        raw_id = args.get("note_id")
        if not isinstance(raw_id, int):
            return {"error": "integer note_id is required"}
        repo = SunshineRepository(session)
        existing = await repo.get_note_by_id(raw_id)
        if existing is None or existing.is_done:
            return {"status": "not_found", "note_id": raw_id}

        raw_summary = args.get("summary")
        new_summary = raw_summary.strip() if isinstance(raw_summary, str) and raw_summary.strip() else None

        update_date = "event_date" in args
        new_date = parse_iso_date(args.get("event_date")) if update_date else existing.event_date
        update_time = "event_time" in args
        new_time = parse_iso_time(args.get("event_time")) if update_time else existing.event_time

        past_err = validate_note_not_in_past(
            event_date=new_date,
            event_time=new_time,
            now_local=now_local,
        )
        if past_err is not None:
            return {"error": "time_in_past", "detail": past_err}

        new_expires = (
            compute_note_expires_at(
                event_date=new_date,
                now_local=now_local,
                tz=self._settings.tz,
            )
            if update_date
            else existing.expires_at
        )
        updated = await repo.update_note(
            note_id=raw_id,
            summary=new_summary,
            event_date=new_date,
            event_time=new_time,
            update_date=update_date,
            update_time=update_time,
            expires_at=new_expires,
            update_expires_at=update_date,
        )
        if updated is None:
            return {"status": "not_found", "note_id": raw_id}
        await session.commit()
        return {
            "status": "ok",
            "note_id": updated.id,
            "summary": updated.summary,
            "event_date": updated.event_date.isoformat() if updated.event_date is not None else None,
            "event_time": updated.event_time.strftime("%H:%M") if updated.event_time is not None else None,
        }

    async def _tool_list_notes(self, *, session: AsyncSession) -> dict[str, JsonValue]:
        notes = await SunshineRepository(session).list_all_active_notes(limit=50)
        items: list[JsonValue] = [
            {
                "id": n.id,
                "summary": n.summary,
                "event_date": n.event_date.isoformat() if n.event_date is not None else None,
                "event_time": n.event_time.strftime("%H:%M") if n.event_time is not None else None,
            }
            for n in notes
        ]
        return {"count": len(notes), "notes": items}

    async def _tool_delete_note(
        self,
        *,
        args: dict[str, JsonValue],
        session: AsyncSession,
    ) -> dict[str, JsonValue]:
        raw_id = args.get("note_id")
        if not isinstance(raw_id, int):
            return {"error": "integer note_id is required"}
        ok = await SunshineRepository(session).mark_note_done(raw_id)
        await session.commit()
        return {"status": "deleted" if ok else "not_found", "note_id": raw_id}

    def _format_plan_entries(self, plan: DailyPlan) -> list[JsonValue]:
        """Formats plan entries with human-readable Russian titles alongside modifier IDs."""
        return [
            {
                "index": entry.index + 1,
                "time": entry.run_at.strftime("%H:%M"),
                "modifiers": [
                    f"{self._modifier_titles[m]} ({m})" if m in self._modifier_titles else m
                    for m in entry.modifier_ids
                ],
            }
            for entry in plan.entries
        ]

    async def _tool_get_plan(self, *, today: date) -> dict[str, JsonValue]:
        if self._plan_store is None:
            return {"error": "plan_store_unavailable"}
        plan = await self._plan_store.get_plan(today)
        if plan is None or not plan.entries:
            return {"date": today.isoformat(), "entries": []}
        return {"date": today.isoformat(), "entries": self._format_plan_entries(plan)}

    async def _tool_reroll_plan(self) -> dict[str, JsonValue]:
        if self._reroll_cb is None:
            return {"error": "reroll_unavailable"}
        updated = await self._reroll_cb()
        if updated is None:
            return {"status": "empty"}
        return {"status": "ok", "entries": self._format_plan_entries(updated)}

    async def _tool_edit_plan(
        self,
        *,
        args: dict[str, JsonValue],
        now_local: datetime,
    ) -> dict[str, JsonValue]:
        if self._plan_store is None:
            return {"error": "plan_store_unavailable"}
        action = str(args.get("action", "")).strip()
        raw_idx = args.get("index")
        index = raw_idx if isinstance(raw_idx, int) else None
        raw_time = args.get("time_hhmm")
        time_hhmm = raw_time.strip() if isinstance(raw_time, str) else None
        raw_mods = args.get("modifier_ids")
        modifier_ids = (
            [item for item in raw_mods if isinstance(item, str)]
            if isinstance(raw_mods, list)
            else None
        )
        registered = self._registered_modifiers or frozenset(self._settings.digest.modifiers.keys())
        updated, err = await self._plan_store.edit_plan(
            plan_date=now_local.date(),
            action=action,
            now_local=now_local,
            registered_ids=registered,
            index=index,
            time_hhmm=time_hhmm,
            modifier_ids=modifier_ids,
        )
        if err is not None or updated is None:
            return {"error": err or "edit_failed"}
        if self._sync_plan_cb is not None:
            await self._sync_plan_cb(updated)
        return {"status": "ok", "entries": self._format_plan_entries(updated)}

    async def _tool_list_recent_digests(
        self,
        *,
        args: dict[str, JsonValue],
        session: AsyncSession,
    ) -> dict[str, JsonValue]:
        raw_limit = args.get("limit")
        limit = max(1, min(15, raw_limit)) if isinstance(raw_limit, int) else 5
        digests = await SunshineRepository(session).list_recent_digests_with_words(limit=limit)
        items: list[JsonValue] = [
            {
                "id": d.id,
                "date": d.created_at.astimezone(self._settings.tz).strftime("%Y-%m-%d %H:%M"),
                "type": d.digest_type,
                "display_word": word,
                "reaction": REACTION_LABEL.get(d.reaction, "none") if d.reaction is not None else "none",
            }
            for d, word in digests
        ]
        return {"count": len(items), "digests": items}


__all__ = [
    "ChatAgentReply",
    "ChatAgentService",
    "ChatHistoryStore",
    "LlmClientError",
    "RerollPlanCallback",
    "SyncPlanCallback",
]
