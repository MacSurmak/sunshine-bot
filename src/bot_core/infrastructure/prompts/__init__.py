"""External Markdown prompt loader package."""

from typing import Final

from bot_core.infrastructure.prompts.loader import PromptLoader, PromptLoadError

__all__: Final[tuple[str, ...]] = ("PromptLoadError", "PromptLoader")
