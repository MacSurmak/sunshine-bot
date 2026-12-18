"""Async OpenWebUI / OpenAI-compatible chat completions client with tool-calling and vision support.

Responsibility:
    Sends stateless Chat Completions requests to OpenWebUI (`/api/chat/completions`)
    or any OpenAI-compatible gateway using the shared `httpx.AsyncClient`, including
    multimodal `user` messages carrying base64-encoded image previews.

Invariants:
    - Never overrides model generation parameters (`temperature`, `top_p`, etc.) so
      OpenWebUI workspace model defaults remain the single source of truth.
    - When `enable_web_search` is True on a call, passes `features.web_search=True`
      and `params.function_calling="legacy"` per OpenWebUI stateless API contract.
    - Multimodal image attachments validate image magic bytes deterministically
      (JPEG/PNG/WebP/GIF) and fail fast on unsupported or empty payloads.
    - Zero `Any` annotations; uses explicit recursive JSON value type aliases.

Dependencies:
    base64, http, json, typing, dataclasses, httpx, pydantic, bot_core.domain.exceptions.

Extension Point:
    Attach OpenWebUI `files` (`Knowledge` collections) via `knowledge_collection_id`
    or add new OpenAI tool schemas in application services.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr

from bot_core.domain.exceptions import BotCoreError

type JsonPrimitive = str | int | float | bool | None
type JsonValue = JsonPrimitive | list[JsonValue] | dict[str, JsonValue]
type ChatMessage = dict[str, JsonValue]
type ToolSchema = dict[str, JsonValue]

_EMPTY_ARGS: Final[str] = "{}"
_JPEG_MAGIC: Final[bytes] = b"\xff\xd8\xff"
_PNG_MAGIC: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_WEBP_MIN_BYTES: Final[int] = 12


class LlmClientError(BotCoreError):
    """Raised when the OpenWebUI / LLM gateway returns an error or invalid payload."""


class _ApiToolFunction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    arguments: str = _EMPTY_ARGS


class _ApiToolCall(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    type: str = "function"
    function: _ApiToolFunction


class _ApiChoiceMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    role: str = "assistant"
    content: str | None = None
    tool_calls: tuple[_ApiToolCall, ...] | None = None


class _ApiChoice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    message: _ApiChoiceMessage
    finish_reason: str | None = None


class _ApiResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    choices: tuple[_ApiChoice, ...]


@dataclass(frozen=True)
class LlmToolCall:
    """Normalized function call requested by the model."""

    call_id: str
    name: str
    arguments: dict[str, JsonValue]
    raw_arguments: str


@dataclass(frozen=True)
class LlmResponse:
    """Parsed assistant turn from OpenWebUI / OpenAI Chat Completions."""

    content: str
    finish_reason: str
    tool_calls: tuple[LlmToolCall, ...]

    def to_assistant_message(self) -> ChatMessage:
        """Converts this response back into a valid OpenAI `assistant` history message."""
        if not self.tool_calls:
            return {"role": "assistant", "content": self.content}
        serialized_calls: list[JsonValue] = [
            {
                "id": tc.call_id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.raw_arguments},
            }
            for tc in self.tool_calls
        ]
        return {
            "role": "assistant",
            "content": self.content if self.content else None,
            "tool_calls": serialized_calls,
        }


def detect_image_mime(image_bytes: bytes) -> str:
    """Deterministically identifies JPEG/PNG/WebP/GIF MIME type from magic bytes."""
    if not image_bytes:
        msg = "Cannot detect MIME type of empty image bytes"
        raise LlmClientError(msg)
    if image_bytes.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if image_bytes.startswith(_PNG_MAGIC):
        return "image/png"
    if (
        len(image_bytes) >= _WEBP_MIN_BYTES
        and image_bytes[:4] == b"RIFF"
        and image_bytes[8:12] == b"WEBP"
    ):
        return "image/webp"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    msg = "Unsupported image bytes format for multimodal LLM input"
    raise LlmClientError(msg)


def make_user_message(text: str, *, image_bytes: bytes | None = None) -> ChatMessage:
    """Builds a standard OpenAI `user` message, attaching `image_bytes` as data URI when given."""
    if image_bytes is None:
        return {"role": "user", "content": text}
    mime = detect_image_mime(image_bytes)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    parts: list[JsonValue] = [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{encoded}"},
        },
    ]
    return {"role": "user", "content": parts}


def make_tool_result_message(call_id: str, payload: dict[str, JsonValue]) -> ChatMessage:
    """Builds a standard OpenAI `tool` role message for the next loop iteration."""
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _parse_tool_args(raw: str) -> dict[str, JsonValue]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = f"Invalid JSON in tool arguments: {exc}"
        raise LlmClientError(msg) from exc
    if not isinstance(parsed, dict):
        msg = "Tool call arguments must decode to a JSON object"
        raise LlmClientError(msg)
    return parsed


class OpenWebUiClient:
    """Async OpenWebUI Chat Completions client preserving model defaults."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        base_url: str,
        api_key: SecretStr,
        model: str,
        timeout_sec: float = 120.0,
        knowledge_collection_id: str = "",
    ) -> None:
        self._http = http_client
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._timeout_sec = timeout_sec
        self._knowledge_collection_id = knowledge_collection_id.strip()

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        tools: Sequence[ToolSchema] | None = None,
        use_web_search: bool = False,
        use_knowledge: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> LlmResponse:
        """Executes a single Chat Completions turn against OpenWebUI."""
        payload: dict[str, JsonValue] = {
            "model": self._model,
            "messages": list(messages),
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        if reasoning_effort is not None and reasoning_effort.strip():
            payload["reasoning_effort"] = reasoning_effort.strip()
        if temperature is not None:
            payload["temperature"] = temperature

        features: dict[str, JsonValue] = {}
        if use_web_search:
            features["web_search"] = True
        if features:
            payload["features"] = features

        if use_knowledge and self._knowledge_collection_id:
            payload["files"] = [{"type": "collection", "id": self._knowledge_collection_id}]

        if use_web_search or (use_knowledge and self._knowledge_collection_id):
            payload["params"] = {"function_calling": "legacy"}

        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        try:
            response = await self._http.post(
                self._base_url,
                json=payload,
                headers=headers,
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            msg = f"OpenWebUI request failed: {exc}"
            raise LlmClientError(msg) from exc

        if response.status_code != HTTPStatus.OK:
            msg = f"OpenWebUI returned HTTP {response.status_code}: {response.text[:300]}"
            raise LlmClientError(msg)

        parsed = _ApiResponse.model_validate(response.json())
        if not parsed.choices:
            msg = "OpenWebUI returned empty choices list"
            raise LlmClientError(msg)

        choice = parsed.choices[0]
        raw_calls = choice.message.tool_calls if choice.message.tool_calls is not None else ()
        tool_calls = tuple(
            LlmToolCall(
                call_id=tc.id,
                name=tc.function.name,
                arguments=_parse_tool_args(tc.function.arguments),
                raw_arguments=tc.function.arguments,
            )
            for tc in raw_calls
        )
        raw_content = choice.message.content if choice.message.content is not None else ""
        finish_reason = choice.finish_reason if choice.finish_reason is not None else "stop"
        return LlmResponse(
            content=raw_content.strip(),
            finish_reason=finish_reason,
            tool_calls=tool_calls,
        )
