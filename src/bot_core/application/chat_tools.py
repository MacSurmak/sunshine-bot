"""OpenAI-compatible tool schema definitions for `ChatAgentService`.

Responsibility:
    Builds the JSON-schema tool lists exposed to the natural-language chat
    agent for regular users (`build_user_tools`) and administrators
    (`build_admin_tools`).

Invariants:
    - Regular users only receive read-only weather lookup tools.
    - Admin tools strictly mirror `ChatAgentService._dispatch_tool`.

Dependencies:
    bot_core.domain.formatting, bot_core.infrastructure.clients.llm.

Extension Point:
    Add new chat-agent tool schemas here alongside their handler in `chat_agent.py`.
"""

from __future__ import annotations

from bot_core.domain.formatting import JsonValue
from bot_core.infrastructure.clients.llm import ToolSchema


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


def build_user_tools() -> list[ToolSchema]:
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
    ]


def build_admin_tools() -> list[ToolSchema]:
    return [
        _tool_def(
            name="add_words",
            description=(
                "Добавить одно или несколько прозвищ в личный словарь word_overrides "
                "(status: favorite — любимое, blocked — чёрный список; по умолчанию favorite) "
                "в именительном падеже ед. ч.; векторы для новых слов считаются в фоне."
            ),
            properties={
                "words": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Список слов в начальной форме (именительный падеж).",
                },
                "status": {
                    "type": "string",
                    "enum": ["favorite", "blocked"],
                    "description": "Статус слова: favorite (любимое, по умолчанию) или blocked (чёрный список).",
                },
                "genders": {
                    "type": "object",
                    "additionalProperties": {"type": "string", "enum": ["masc", "femn", "neut"]},
                    "description": (
                        "Необязательный словарь грамматического рода для слов из words "
                        "(masc — мужской, femn — женский, neut — средний)."
                    ),
                },
            },
            required=["words"],
        ),
        _tool_def(
            name="delete_word_override",
            description="Удалить слово из личного словаря word_overrides.",
            properties={
                "word": {"type": "string", "description": "Слово для удаления."},
            },
            required=["word"],
        ),
        _tool_def(
            name="list_word_overrides",
            description="Показать все слова из личного словаря word_overrides (favorite/blocked) и статус их векторов.",
            properties={},
        ),
        _tool_def(
            name="pin_nickname",
            description=(
                "Закрепить любое слово в начальной форме для ближайшего выпуска, "
                "на сегодня, на завтра или на указанную дату."
            ),
            properties={
                "word": {
                    "type": "string",
                    "description": "Слово в начальной форме (именительный падеж).",
                },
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
                    "description": "Локальное время события в 24ч формате HH:MM (если известно).",
                },
            },
            required=["summary"],
        ),
        _tool_def(
            name="update_note",
            description="Изменить текст, дату или время существующей активной заметки по её ID.",
            properties={
                "note_id": {"type": "integer", "description": "Числовой ID заметки."},
                "summary": {"type": "string", "description": "Новый текст заметки (если меняется)."},
                "event_date": {
                    "type": ["string", "null"],
                    "description": "Новая дата YYYY-MM-DD или null для сброса даты.",
                },
                "event_time": {
                    "type": ["string", "null"],
                    "description": "Новое локальное время HH:MM (24ч) или null для сброса времени.",
                },
            },
            required=["note_id"],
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
        _tool_def(
            name="edit_daily_plan",
            description=(
                "Точечно изменить сегодняшний план выпусков: перенести время выпуска (`reschedule`), "
                "поменять модификаторы (`set_modifiers`), добавить выпуск (`add`) или удалить будущий (`remove`)."
            ),
            properties={
                "action": {
                    "type": "string",
                    "enum": ["reschedule", "set_modifiers", "add", "remove"],
                    "description": "Тип правки плана.",
                },
                "index": {
                    "type": "integer",
                    "description": "Порядковый номер выпуска (1..N) для reschedule/set_modifiers/remove.",
                },
                "time_hhmm": {
                    "type": "string",
                    "description": "Время в формате HH:MM (24ч) для reschedule/add.",
                },
                "modifier_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Список ID модификаторов для set_modifiers/add.",
                },
            },
            required=["action"],
        ),
        _tool_def(
            name="list_recent_digests",
            description="Показать последние отправленные дайджесты с датой, прозвищем и реакцией (-1/0/1: meh/ok/like).",
            properties={
                "limit": {
                    "type": "integer",
                    "description": "Сколько последних дайджестов вернуть (1..15, по умолчанию 5).",
                },
            },
        ),
    ]


