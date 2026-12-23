"""Natural-language LLM chat assistant with role-scoped tool calling.

Responsibility:
    Handles free-text Telegram messages (outside active FSM flows) by routing
    requests through OpenWebUI function calling: weather lookups, favorites,
    saved places for all users; curated pet names (with on-demand embedding),
    pinned nickname overrides (next digest / today / tomorrow / date), context
    notes, and daily plan inspection/reroll for administrators.

Invariants:
    - Zero slash-command parsing; natural Russian language + tool calling only.
    - Non-admin users never receive admin tool schemas and cannot invoke them.
    - Strictly typed (`JsonValue`, zero `Any`, zero `object`).
    - Bounded tool loop (`_MAX_TOOL_STEPS`) to prevent runaway LLM calls.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from bot_core.application.daily_planner import DailyPlan, DailyPlanStore
from bot_core.application.pinned_nickname import PinnedNicknameStore
from bot_core.config.settings import Settings
from bot_core.domain.formatting import JsonValue, format_russian_date
from bot_core.domain.models import User
from bot_core.infrastructure.clients.embedder import EmbedderClient, EmbedderError
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    OpenWebUiClient,
    ToolSchema,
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
from bot_core.infrastructure.nicknames.sampler import NicknameSpaceStore, SamplerError
from bot_core.infrastructure.prompts.loader import PromptLoader

_PROMPT_NAME: Final[str] = "chat_agent"
_MAX_TOOL_STEPS: Final[int] = 4
_DEFAULT_EXPIRY_DAYS: Final[int] = 1
_TIME_PARTS_COUNT: Final[int] = 2

type RerollPlanCallback = Callable[[], Awaitable[DailyPlan | None]]


@dataclass(frozen=True)
class ChatAgentReply:
    """Structured outcome of a natural-language chat turn."""

    text: str
    weather_snapshot: WeatherSnapshot | None = None
    city_options: tuple[GeoCandidate, ...] = ()
    open_favorites: bool = False


def _tool_def(
    *,
    name: str,
    description: str,
    properties: dict[str, JsonValue],
    required: list[str] | None = None,
) -> ToolSchema:
    params: dict[str, JsonValue] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        params["required"] = list(required)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }


def _build_user_tools() -> list[ToolSchema]:
    return [
        _tool_def(
            name="get_weather",
            description="Узнать текущую погоду в указанном городе и показать карточку погоды.",
            properties={
                "city": {
                    "type": "string",
                    "description": "Название города (на русском или английском).",
                },
            },
            required=["city"],
        ),
        _tool_def(
            name="list_saved_places",
            description="Показать список сохранённых городов и текущее местоположение.",
            properties={},
        ),
        _tool_def(
            name="open_favorites",
            description="Открыть коллекцию избранных дайджестов.",
            properties={},
        ),
    ]


def _build_admin_tools() -> list[ToolSchema]:
    return [
        _tool_def(
            name="add_pet_names",
            description=(
                "Добавить одно или несколько домашних прозвищ в постоянный список "
                "и сразу вычислить их векторы для рекомендаций."
            ),
            properties={
                "words": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Список прозвищ для добавления.",
                },
            },
            required=["words"],
        ),
        _tool_def(
            name="delete_pet_name",
            description="Удалить прозвище из списка домашних прозвищ.",
            properties={
                "word": {"type": "string", "description": "Прозвище для удаления."},
            },
            required=["word"],
        ),
        _tool_def(
            name="list_pet_names",
            description="Показать все сохранённые домашние прозвища.",
            properties={},
        ),
        _tool_def(
            name="pin_nickname",
            description=(
                "Закрепить конкретное прозвище для ближайшего выпуска, на сегодня, "
                "на завтра или на указанную дату."
            ),
            properties={
                "word": {"type": "string", "description": "Слово/прозвище для обращения."},
                "scope": {
                    "type": "string",
                    "enum": ["next", "today", "tomorrow", "date"],
                    "description": "next — только ближайший выпуск; today/tomorrow/date — на весь день.",
                },
                "target_date": {
                    "type": "string",
                    "description": "Дата в формате YYYY-MM-DD (обязательна при scope='date').",
                },
            },
            required=["word", "scope"],
        ),
        _tool_def(
            name="clear_pinned_nickname",
            description="Снять закреплённое прозвище.",
            properties={
                "scope": {
                    "type": "string",
                    "enum": ["next", "today", "tomorrow", "date", "all"],
                    "description": "Какой пин снять.",
                },
                "target_date": {
                    "type": "string",
                    "description": "Дата в формате YYYY-MM-DD (при scope='date').",
                },
            },
            required=["scope"],
        ),
        _tool_def(
            name="get_pinned_nicknames",
            description="Показать активные закреплённые прозвища (на ближайший выпуск и ближайшие дни).",
            properties={},
        ),
        _tool_def(
            name="add_note",
            description="Добавить заметку/напоминание о событии или плане.",
            properties={
                "summary": {"type": "string", "description": "Краткий текст заметки."},
                "event_date": {
                    "type": "string",
                    "description": "Дата события в формате YYYY-MM-DD (если известна).",
                },
                "event_time": {
                    "type": "string",
                    "description": "Время события в формате HH:MM (если известно).",
                },
            },
            required=["summary"],
        ),
        _tool_def(
            name="list_notes",
            description="Показать активные заметки и напоминания с их ID.",
            properties={},
        ),
        _tool_def(
            name="delete_note",
            description="Удалить (отметить выполненной) заметку по её числовому ID.",
            properties={
                "note_id": {"type": "integer", "description": "Числовой ID заметки."},
            },
            required=["note_id"],
        ),
        _tool_def(
            name="get_daily_plan",
            description="Показать сегодняшний план выпусков дайджеста.",
            properties={},
        ),
        _tool_def(
            name="reroll_daily_plan",
            description="Пересобрать оставшиеся на сегодня выпуски дайджеста.",
            properties={},
        ),
    ]


def _parse_iso_date(raw: JsonValue) -> date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _parse_iso_time(raw: JsonValue) -> time | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    parts = raw.strip().split(":")
    if len(parts) != _TIME_PARTS_COUNT:
        return None
    try:
        return time(int(parts[0]), int(parts[1]))
    except ValueError:
        return None


class _TurnArtifacts:
    """Mutable side-effect collector for rich Telegram UI actions during one chat turn."""

    def __init__(self) -> None:
        self.weather_snapshot: WeatherSnapshot | None = None
        self.city_options: tuple[GeoCandidate, ...] = ()
        self.open_favorites: bool = False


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
        pinned_store: PinnedNicknameStore | None = None,
        daily_plan_store: DailyPlanStore | None = None,
        reroll_plan_cb: RerollPlanCallback | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_loader
        self._weather = openweather_client
        self._settings = settings
        self._space_store = nickname_space_store
        self._embedder = embedder_client
        self._pinned = pinned_store
        self._plan_store = daily_plan_store
        self._reroll_cb = reroll_plan_cb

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
        context_header = (
            f"Текущая дата и время: {now_local.strftime('%Y-%m-%d %H:%M')} "
            f"({format_russian_date(now_local.date())}, {self._settings.app.timezone}).\n"
            f"Роль собеседника: {role_label}."
        )
        tools = _build_user_tools()
        if user.is_admin:
            tools.extend(_build_admin_tools())

        messages: list[ChatMessage] = [
            {"role": "system", "content": f"{system_prompt}\n\n{context_header}"},
            {"role": "user", "content": text},
        ]
        artifacts = _TurnArtifacts()

        for _ in range(_MAX_TOOL_STEPS):
            response = await self._llm.complete(messages=messages, tools=tools)
            if not response.tool_calls:
                return ChatAgentReply(
                    text=response.content.strip(),
                    weather_snapshot=artifacts.weather_snapshot,
                    city_options=artifacts.city_options,
                    open_favorites=artifacts.open_favorites,
                )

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
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        # Final synthesis turn without tools if loop limit reached
        final = await self._llm.complete(messages=messages)
        return ChatAgentReply(
            text=final.content.strip(),
            weather_snapshot=artifacts.weather_snapshot,
            city_options=artifacts.city_options,
            open_favorites=artifacts.open_favorites,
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
            "open_favorites": lambda: self._tool_open_favorites(artifacts=artifacts),
        }
        if name in user_handlers:
            return await user_handlers[name]()
        if not user.is_admin:
            return {"error": "admin_only"}
        today = now_local.date()
        admin_handlers: dict[str, Callable[[], Awaitable[dict[str, JsonValue]]]] = {
            "add_pet_names": lambda: self._tool_add_pet_names(args=args, user=user, session=session),
            "delete_pet_name": lambda: self._tool_delete_pet_name(args=args, session=session),
            "list_pet_names": lambda: self._tool_list_pet_names(session=session),
            "pin_nickname": lambda: self._tool_pin_nickname(args=args, today=today),
            "clear_pinned_nickname": lambda: self._tool_clear_pinned(args=args, today=today),
            "get_pinned_nicknames": lambda: self._tool_get_pinned(today=today),
            "add_note": lambda: self._tool_add_note(args=args, user=user, session=session),
            "list_notes": lambda: self._tool_list_notes(session=session),
            "delete_note": lambda: self._tool_delete_note(args=args, session=session),
            "get_daily_plan": lambda: self._tool_get_plan(today=today),
            "reroll_daily_plan": self._tool_reroll_plan,
        }
        handler = admin_handlers.get(name)
        if handler is None:
            return {"error": f"unknown_tool:{name}"}
        return await handler()

    async def _tool_open_favorites(self, *, artifacts: _TurnArtifacts) -> dict[str, JsonValue]:
        artifacts.open_favorites = True
        return {"status": "ok", "action": "favorites_opened"}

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

    async def _tool_add_pet_names(
        self,
        *,
        args: dict[str, JsonValue],
        user: User,
        session: AsyncSession,
    ) -> dict[str, JsonValue]:
        raw_words = args.get("words")
        if not isinstance(raw_words, list):
            return {"error": "words list is required"}
        words = [
            " ".join(str(item).split()).strip()
            for item in raw_words
            if isinstance(item, str) and item.strip()
        ]
        if not words:
            return {"error": "words list is empty"}

        repo = SunshineRepository(session)
        for word in words:
            await repo.add_pet_name(word=word, added_by=user.telegram_id, source="manual")
        await session.commit()

        embedded_count = 0
        embed_status = "embedder_or_space_not_configured"
        embed_error: str | None = None
        if self._space_store is not None and self._embedder is not None:
            vocab = self._space_store.space.word_to_index
            missing = [w for w in words if w.lower() not in vocab]
            if not missing:
                embed_status = "already_in_space"
            else:
                try:
                    vectors = await self._embedder.embed_texts(missing)
                    embedded_count = await self._space_store.append_words(missing, vectors)
                    embed_status = "embedded"
                except (EmbedderError, SamplerError) as exc:
                    logger.error("Chat agent on-demand embedding failed: {}", exc)
                    embed_status = "embedder_error"
                    embed_error = str(exc)

        payload: dict[str, JsonValue] = {
            "status": "ok",
            "added": list(words),
            "embedded_count": embedded_count,
            "embed_status": embed_status,
        }
        if embed_error is not None:
            payload["embed_error"] = embed_error
        return payload

    async def _tool_delete_pet_name(
        self,
        *,
        args: dict[str, JsonValue],
        session: AsyncSession,
    ) -> dict[str, JsonValue]:
        word = str(args.get("word", "")).strip()
        if not word:
            return {"error": "word is required"}
        deleted = await SunshineRepository(session).delete_pet_name(word)
        await session.commit()
        return {"status": "deleted" if deleted else "not_found", "word": word}

    async def _tool_list_pet_names(self, *, session: AsyncSession) -> dict[str, JsonValue]:
        items = await SunshineRepository(session).list_active_pet_names()
        vocab = self._space_store.space.word_to_index if self._space_store is not None else {}
        payload: list[JsonValue] = [
            {
                "word": item.word,
                "source": item.source,
                "has_vector": item.lemma in vocab,
            }
            for item in items
        ]
        return {"count": len(items), "pet_names": payload}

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
        if scope == "next":
            saved = await self._pinned.pin_next(word)
            return {"status": "ok", "word": saved, "scope": "next"}
        scope_dates: dict[str, date | None] = {
            "today": today,
            "tomorrow": today + timedelta(days=1),
            "date": _parse_iso_date(args.get("target_date")),
        }
        target = scope_dates.get(scope)
        if target is None:
            return {"error": f"invalid scope or target_date: {scope}"}
        saved = await self._pinned.pin_for_date(target, word)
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
        target = _parse_iso_date(args.get("target_date"))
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
    ) -> dict[str, JsonValue]:
        summary = str(args.get("summary", "")).strip()
        if not summary:
            return {"error": "summary is required"}
        event_date = _parse_iso_date(args.get("event_date"))
        event_time = _parse_iso_time(args.get("event_time"))
        expires_at: datetime | None = None
        if event_date is not None:
            exp_local = datetime.combine(
                event_date + timedelta(days=_DEFAULT_EXPIRY_DAYS),
                time(23, 59),
                tzinfo=self._settings.tz,
            )
            expires_at = exp_local.astimezone(UTC)
        note = await SunshineRepository(session).create_note(
            author_telegram_id=user.telegram_id,
            raw_text=summary,
            summary=summary,
            event_date=event_date,
            event_time=event_time,
            expires_at=expires_at,
        )
        await session.commit()
        return {
            "status": "ok",
            "note_id": note.id,
            "summary": note.summary,
            "event_date": event_date.isoformat() if event_date is not None else None,
            "event_time": event_time.strftime("%H:%M") if event_time is not None else None,
        }

    async def _tool_list_notes(self, *, session: AsyncSession) -> dict[str, JsonValue]:
        notes = await SunshineRepository(session).list_all_active_notes(limit=20)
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

    async def _tool_get_plan(self, *, today: date) -> dict[str, JsonValue]:
        if self._plan_store is None:
            return {"error": "plan_store_unavailable"}
        plan = await self._plan_store.get_plan(today)
        if plan is None or not plan.entries:
            return {"date": today.isoformat(), "entries": []}
        entries: list[JsonValue] = [
            {
                "index": entry.index + 1,
                "time": entry.run_at.strftime("%H:%M"),
                "modifiers": list(entry.modifier_ids),
            }
            for entry in plan.entries
        ]
        return {"date": today.isoformat(), "entries": entries}

    async def _tool_reroll_plan(self) -> dict[str, JsonValue]:
        if self._reroll_cb is None:
            return {"error": "reroll_unavailable"}
        updated = await self._reroll_cb()
        if updated is None:
            return {"status": "empty"}
        entries: list[JsonValue] = [
            {
                "index": entry.index + 1,
                "time": entry.run_at.strftime("%H:%M"),
                "modifiers": list(entry.modifier_ids),
            }
            for entry in updated.entries
        ]
        return {"status": "ok", "entries": entries}


__all__ = ["ChatAgentReply", "ChatAgentService", "LlmClientError", "RerollPlanCallback"]
