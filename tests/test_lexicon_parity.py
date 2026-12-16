"""Tests for YAML locale loading, placeholder parity enforcement, and pluralization.

Responsibility:
    Verifies that shipped `locales/ru` and `locales/en` bundles pass strict Pydantic
    validation, that mismatched placeholders fail fast with `LexiconValidationError`,
    and that `plural_ru` selects accurate Slavic forms.

Invariants:
    - Runs completely offline against `locales/` and temporary directories.

Dependencies:
    pathlib, pytest, bot_core.domain.exceptions, bot_core.lexicon.*.

Extension Point:
    Automatically validates any newly added keys/languages as soon as they are added.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Bot
from aiogram.types import BotCommandScopeChat

from bot_core.domain.exceptions import LexiconValidationError
from bot_core.lexicon.loader import LexiconRegistry, load_lexicon
from bot_core.lexicon.plural import plural_ru
from bot_core.presentation.keyboards.commands import sync_user_commands


def test_repo_locales_load_with_full_parity(test_lexicon: LexiconRegistry) -> None:
    """Both RU and EN locales load cleanly and expose typed attributes."""
    ru = test_lexicon.get("ru")
    en = test_lexicon.get("en")
    assert "{name}" in ru.common.main_menu_title
    assert "{name}" in en.common.main_menu_title
    assert test_lexicon.get("de") == ru


def test_placeholder_mismatch_raises_validation_error(tmp_path: Path) -> None:
    """Mismatched `{placeholder}` variables between languages fail fast at startup."""
    for lang, common_body in (
        ("ru", 'main_menu_title: "Hi {name}"\n'),
        ("en", 'main_menu_title: "Hi {wrong_var}"\n'),
    ):
        lang_dir = tmp_path / lang
        lang_dir.mkdir(parents=True)
        # Copy real locales as baseline, then overwrite common.yaml key
        src_root = Path(__file__).resolve().parent.parent / "locales" / lang
        for section in ("common", "admin", "errors", "sunshine"):
            content = (src_root / f"{section}.yaml").read_text(encoding="utf-8")
            if section == "common" and lang == "en":
                content = content.replace("{name}", "{wrong_var}")
            (lang_dir / f"{section}.yaml").write_text(content, encoding="utf-8")
        _ = common_body

    with pytest.raises(LexiconValidationError, match="Placeholder mismatch"):
        load_lexicon(tmp_path, languages=("ru", "en"), default_language="ru")


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, "дней"),
        (1, "день"),
        (2, "дня"),
        (4, "дня"),
        (5, "дней"),
        (11, "дней"),
        (14, "дней"),
        (21, "день"),
        (22, "дня"),
        (25, "дней"),
    ],
)
def test_plural_ru(count: int, expected: str) -> None:
    """Selects grammatically correct Russian plural forms across edge cases."""
    assert plural_ru(count, ("день", "дня", "дней")) == expected

@pytest.mark.asyncio
async def test_sync_user_commands_sets_chat_scope_and_admin_cmd(
    test_lexicon: LexiconRegistry,
) -> None:
    """sync_user_commands translates native menu per chat and includes /admin for admins only."""
    mock_bot = MagicMock(spec=Bot)
    mock_bot.set_my_commands = AsyncMock(return_value=True)

    await sync_user_commands(mock_bot, test_lexicon, chat_id=42, lang="en", is_admin=True)
    call_kwargs = mock_bot.set_my_commands.await_args.kwargs
    assert call_kwargs["scope"] == BotCommandScopeChat(chat_id=42)
    names = [c.command for c in call_kwargs["commands"]]
    assert "admin" in names
    assert call_kwargs["commands"][0].description == test_lexicon.get("en").common.cmd_start_desc

    await sync_user_commands(mock_bot, test_lexicon, chat_id=43, lang="ru", is_admin=False)
    user_kwargs = mock_bot.set_my_commands.await_args.kwargs
    assert "admin" not in [c.command for c in user_kwargs["commands"]]
