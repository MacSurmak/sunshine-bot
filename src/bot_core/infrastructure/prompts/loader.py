"""External Markdown prompt file loader with live hot-reload support.

Responsibility:
    Loads LLM system prompts from `prompts/<name>.md` on disk using non-blocking
    async I/O (`asyncio.to_thread`) so prompt wording can be iterated live without
    rebuilding the Docker image or hardcoding multi-line prompts in Python modules.

Invariants:
    - Never performs blocking file I/O directly on the asyncio event loop.
    - Rejects path traversal (`..`, `/`, `\\`) in prompt names.
    - Fails fast with `PromptLoadError` if a required prompt file is missing or empty.

Dependencies:
    asyncio, pathlib, bot_core.domain.exceptions.

Extension Point:
    Add new `.md` files under `prompts/` and load them via `await prompt_loader.read("<name>")`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from bot_core.domain.exceptions import BotCoreError


class PromptLoadError(BotCoreError):
    """Raised when an external prompt file is missing, invalid, or empty."""


def _read_prompt_sync(path: Path) -> str:
    if not path.is_file():
        msg = f"Prompt file not found: '{path}'"
        raise PromptLoadError(msg)
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        msg = f"Prompt file is empty: '{path}'"
        raise PromptLoadError(msg)
    return content


class PromptLoader:
    """Async reader for external Markdown system prompts stored under `prompts/`."""

    def __init__(self, prompts_dir: Path) -> None:
        """Initializes the loader pointing to the root prompts directory."""
        self._dir = prompts_dir

    @property
    def prompts_dir(self) -> Path:
        """Returns the resolved prompts directory path."""
        return self._dir

    def _resolve_path(self, name: str) -> Path:
        if not name or "/" in name or "\\" in name or ".." in name:
            msg = f"Invalid prompt name: '{name}'"
            raise PromptLoadError(msg)
        return self._dir / f"{name}.md"

    async def read(self, name: str) -> str:
        """Reads and returns `prompts/<name>.md` asynchronously (live on each call)."""
        path = self._resolve_path(name)
        return await asyncio.to_thread(_read_prompt_sync, path)
