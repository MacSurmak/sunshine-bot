"""Reusable typed SubagentRunner for isolated modifier LLM tool loops.

Responsibility:
    Runs a bounded, isolated OpenAI-compatible tool-calling loop with a static
    system prompt loaded from `prompts/<prompt_name>.md`, optional multimodal
    image attachments, custom modifier tools, and a strictly validated Pydantic
    `submit_result` output schema.

Invariants:
    - Serializes concurrent LLM calls via `asyncio.Semaphore` so local GPU
      backends are never overloaded when DAG layers run I/O concurrently.
    - System prompt is 100% static per subagent spec for optimal KV-cache reuse.
    - Fails fast with `SubagentError` if the model fails to call `submit_result`
      or returns an invalid payload after the bounded step budget.
    - Zero `Any`, zero `object`, zero silent fallbacks.

Dependencies:
    asyncio, collections.abc, dataclasses, json, typing, loguru, pydantic,
    bot_core.domain.exceptions, bot_core.domain.formatting,
    bot_core.infrastructure.clients.llm, bot_core.infrastructure.prompts.loader.

Extension Point:
    Define new `SubagentSpec` instances in modifier modules with dedicated
    `prompts/subagents/<name>.md` files and Pydantic output models.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Final

from loguru import logger
from pydantic import BaseModel, ValidationError

from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue
from bot_core.infrastructure.clients.llm import (
    ChatMessage,
    LlmClientError,
    OpenWebUiClient,
    ToolSchema,
    make_tool_result_message,
    make_user_message,
)
from bot_core.infrastructure.prompts.loader import PromptLoader, PromptLoadError

_SUBMIT_TOOL_NAME: Final[str] = "submit_result"


class SubagentError(BotCoreError):
    """Raised when an isolated modifier subagent fails to produce a valid result."""


@dataclass(frozen=True)
class SubagentTool:
    """Single callable tool exposed to a modifier subagent."""

    name: str
    schema: ToolSchema
    handler: Callable[[dict[str, JsonValue]], Awaitable[dict[str, JsonValue]]]


@dataclass(frozen=True)
class SubagentSpec[OutputT: BaseModel]:
    """Declarative specification for running an isolated typed modifier subagent."""

    name: str
    prompt_name: str
    output_schema: type[OutputT]
    tools: tuple[SubagentTool, ...] = ()
    max_steps: int = 6
    post_validate: Callable[[OutputT], str | None] | None = None


def _build_submit_schema(output_schema: type[BaseModel]) -> ToolSchema:
    """Builds the OpenAI function tool schema directly from a Pydantic v2 model."""
    raw_json = json.dumps(output_schema.model_json_schema(), ensure_ascii=False)
    parameters: JsonValue = json.loads(raw_json)
    return {
        "type": "function",
        "function": {
            "name": _SUBMIT_TOOL_NAME,
            "description": "Submit the final validated structured output for this task.",
            "parameters": parameters,
        },
    }


class SubagentRunner:
    """Bounded async subagent executor with GPU-friendly concurrency throttling."""

    def __init__(
        self,
        *,
        llm_client: OpenWebUiClient,
        prompt_loader: PromptLoader,
        max_concurrency: int = 1,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_loader
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def run[OutputT: BaseModel](
        self,
        spec: SubagentSpec[OutputT],
        *,
        user_prompt: str,
        images: Sequence[bytes] = (),
        labeled_images: Sequence[tuple[str, bytes]] = (),
        on_step: Callable[[str], Awaitable[None]] | None = None,
        on_llm_call: Callable[[], None] | None = None,
    ) -> OutputT:
        """Executes `spec` in isolation and returns a validated `OutputT` instance."""
        try:
            system_prompt = await self._prompts.read(spec.prompt_name)
        except PromptLoadError as exc:
            msg = f"Subagent '{spec.name}' failed to load prompt '{spec.prompt_name}': {exc}"
            raise SubagentError(msg) from exc

        tool_map: dict[str, SubagentTool] = {tool.name: tool for tool in spec.tools}
        submit_schema = _build_submit_schema(spec.output_schema)
        all_schemas: tuple[ToolSchema, ...] = (
            *(tool.schema for tool in spec.tools),
            submit_schema,
        )
        messages: list[ChatMessage] = [
            {"role": "system", "content": system_prompt},
            make_user_message(user_prompt, images=images, labeled_images=labeled_images),
        ]

        async with self._semaphore:
            return await self._execute_loop(
                spec=spec,
                messages=messages,
                tool_map=tool_map,
                all_schemas=all_schemas,
                submit_schema=submit_schema,
                on_step=on_step,
                on_llm_call=on_llm_call,
            )

    @staticmethod
    def _format_tool_trace(
        *,
        spec_name: str,
        tool_name: str,
        arguments: dict[str, JsonValue],
        payload: dict[str, JsonValue],
    ) -> str:
        err = payload.get("error")
        if isinstance(err, str) and err:
            return f"Субагент {spec_name}: {tool_name} → ошибка"
        query = arguments.get("query")
        if isinstance(query, str) and query.strip():
            short_q = query.strip()[:48]
            results = payload.get("results")
            papers = payload.get("papers")
            suffix = (
                f" → {len(results)} снипп."
                if isinstance(results, list)
                else (f" → {len(papers)} статей" if isinstance(papers, list) else "")
            )
            return f"Субагент {spec_name}: {tool_name}(«{short_q}»){suffix}"
        doi = arguments.get("doi")
        if isinstance(doi, str) and doi.strip():
            return f"Субагент {spec_name}: {tool_name}({doi.strip()}) → ok"
        candidates = payload.get("candidates")
        if isinstance(candidates, list):
            return f"Субагент {spec_name}: {tool_name} → {len(candidates)} вариантов"
        return f"Субагент {spec_name}: {tool_name} → ok"

    def _validate_with_post[OutputT: BaseModel](
        self,
        spec: SubagentSpec[OutputT],
        arguments: dict[str, JsonValue],
    ) -> tuple[OutputT | None, str]:
        validated, error_text = self._validate_output(spec.output_schema, arguments)
        if validated is not None and spec.post_validate is not None:
            post_err = spec.post_validate(validated)
            if post_err is not None:
                return None, post_err
        return validated, error_text

    async def _execute_loop[OutputT: BaseModel](
        self,
        *,
        spec: SubagentSpec[OutputT],
        messages: list[ChatMessage],
        tool_map: dict[str, SubagentTool],
        all_schemas: tuple[ToolSchema, ...],
        submit_schema: ToolSchema,
        on_step: Callable[[str], Awaitable[None]] | None,
        on_llm_call: Callable[[], None] | None,
    ) -> OutputT:
        for step in range(1, spec.max_steps + 1):
            if on_step is not None:
                await on_step(f"Субагент {spec.name} (шаг {step}): запрос к LLM…")
            if on_llm_call is not None:
                on_llm_call()
            # Force submit_result on the final step so gathered research is never wasted.
            step_schemas = (submit_schema,) if step == spec.max_steps else all_schemas
            try:
                response = await self._llm.complete(messages, tools=step_schemas)
            except LlmClientError as exc:
                msg = f"Subagent '{spec.name}' LLM call failed on step {step}: {exc}"
                raise SubagentError(msg) from exc

            messages.append(response.to_assistant_message())
            if not response.tool_calls:
                messages.append(
                    make_user_message(
                        f"Вызови инструмент `{_SUBMIT_TOOL_NAME}` со строго заполненной структурой."
                    )
                )
                continue

            for tool_call in response.tool_calls:
                if tool_call.name == _SUBMIT_TOOL_NAME:
                    validated, error_text = self._validate_with_post(spec, tool_call.arguments)
                    if validated is not None:
                        if on_step is not None:
                            await on_step(f"Субагент {spec.name}: готово ✓")
                        return validated
                    logger.warning(
                        "Subagent '{}' submitted invalid output on step {}: {}",
                        spec.name,
                        step,
                        error_text,
                    )
                    if on_step is not None:
                        await on_step(f"Субагент {spec.name}: ошибка валидации → повтор")
                    messages.append(
                        make_tool_result_message(
                            tool_call.call_id,
                            {"error": error_text},
                        )
                    )
                    continue

                tool = tool_map.get(tool_call.name)
                if tool is None:
                    messages.append(
                        make_tool_result_message(
                            tool_call.call_id,
                            {"error": f"Unknown tool '{tool_call.name}'"},
                        )
                    )
                    continue

                tool_payload = await tool.handler(tool_call.arguments)
                if on_step is not None:
                    await on_step(
                        self._format_tool_trace(
                            spec_name=spec.name,
                            tool_name=tool_call.name,
                            arguments=tool_call.arguments,
                            payload=tool_payload,
                        )
                    )
                messages.append(make_tool_result_message(tool_call.call_id, tool_payload))

        msg = f"Subagent '{spec.name}' exhausted max_steps={spec.max_steps} without valid output"
        raise SubagentError(msg)

    @staticmethod
    def _validate_output[OutputT: BaseModel](
        schema: type[OutputT],
        arguments: dict[str, JsonValue],
    ) -> tuple[OutputT | None, str]:
        try:
            return schema.model_validate(arguments), ""
        except ValidationError as exc:
            return None, f"Validation failed: {exc}"
