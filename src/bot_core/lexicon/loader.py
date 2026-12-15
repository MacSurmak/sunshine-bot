"""YAML locale loader with startup key and placeholder parity verification.

Responsibility:
    Loads modular YAML files (`common.yaml`, `admin.yaml`, `errors.yaml`) for every
    configured language, validates them against `LexiconSchema`, and verifies that
    every `{placeholder}` set matches identically across all languages.

Invariants:
    - Explicit file list (zero `glob`/`rglob` filesystem heuristics).
    - Fails fast with `LexiconValidationError` on missing file, invalid schema,
      or placeholder mismatch across languages.

Dependencies:
    pyyaml, pydantic, string.Formatter, bot_core.lexicon.schema, bot_core.domain.exceptions.

Extension Point:
    Add new section names to `_LOCALE_SECTIONS` when extending `LexiconSchema`.
"""

from __future__ import annotations

from pathlib import Path
from string import Formatter
from typing import Final

import yaml
from pydantic import ValidationError

from bot_core.domain.exceptions import LexiconValidationError
from bot_core.lexicon.schema import LexiconSchema

_LOCALE_SECTIONS: Final[tuple[str, ...]] = ("common", "admin", "errors")


def _extract_placeholders(template: str) -> frozenset[str]:
    """Extracts named format placeholders from a template string."""
    names: set[str] = set()
    for _, field_name, _, _ in Formatter().parse(template):
        if field_name is not None:
            names.add(field_name)
    return frozenset(names)


def _flatten_templates(schema: LexiconSchema) -> dict[str, str]:
    """Flattens a validated LexiconSchema into `section.key -> template` mapping."""
    flat: dict[str, str] = {}
    dumped = schema.model_dump()
    for section_name, section_map in dumped.items():
        if isinstance(section_map, dict):
            for key, value in section_map.items():
                flat[f"{section_name}.{key}"] = str(value)
    return flat


class LexiconRegistry:
    """Immutable runtime registry providing typed locale bundles by language code."""

    def __init__(
        self,
        bundles: dict[str, LexiconSchema],
        *,
        default_language: str,
    ) -> None:
        """Initializes registry with validated language bundles."""
        if default_language not in bundles:
            msg = f"Default language '{default_language}' is missing from loaded bundles"
            raise LexiconValidationError(msg)
        self._bundles: Final[dict[str, LexiconSchema]] = dict(bundles)
        self._default_language: Final[str] = default_language

    @property
    def default_language(self) -> str:
        """Returns the configured fallback language code."""
        return self._default_language

    @property
    def supported_languages(self) -> tuple[str, ...]:
        """Returns all loaded language codes."""
        return tuple(self._bundles.keys())

    def get(self, lang: str | None) -> LexiconSchema:
        """Returns the LexiconSchema for `lang`, falling back to `default_language`."""
        if lang is not None and lang in self._bundles:
            return self._bundles[lang]
        return self._bundles[self._default_language]


def load_lexicon(
    locales_dir: Path,
    *,
    languages: tuple[str, ...],
    default_language: str,
) -> LexiconRegistry:
    """Loads, validates, and cross-checks YAML locales for all configured languages.

    Args:
        locales_dir: Root directory containing per-language subdirectories.
        languages: Ordered tuple of language codes to load (e.g. ("ru", "en")).
        default_language: Canonical fallback language code.

    Returns:
        Validated LexiconRegistry.

    Raises:
        LexiconValidationError: If any file is missing, fails schema validation,
            or has placeholder mismatches relative to `default_language`.
    """
    bundles: dict[str, LexiconSchema] = {}
    for lang in languages:
        sections: dict[str, dict[str, str]] = {}
        for section in _LOCALE_SECTIONS:
            file_path = locales_dir / lang / f"{section}.yaml"
            if not file_path.is_file():
                msg = f"Missing locale file: '{file_path}'"
                raise LexiconValidationError(msg)
            raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                msg = f"Locale file '{file_path}' must contain a YAML mapping"
                raise LexiconValidationError(msg)
            sections[section] = {str(k): str(v) for k, v in raw.items()}

        try:
            bundles[lang] = LexiconSchema.model_validate(sections)
        except ValidationError as exc:
            msg = f"Locale schema validation failed for language '{lang}': {exc}"
            raise LexiconValidationError(msg) from exc

    reference = _flatten_templates(bundles[default_language])
    for lang, schema in bundles.items():
        if lang == default_language:
            continue
        candidate = _flatten_templates(schema)
        for full_key, ref_tpl in reference.items():
            ref_vars = _extract_placeholders(ref_tpl)
            cand_vars = _extract_placeholders(candidate[full_key])
            if ref_vars != cand_vars:
                msg = (
                    f"Placeholder mismatch for '{full_key}' in '{lang}': "
                    f"expected {sorted(ref_vars)}, got {sorted(cand_vars)}"
                )
                raise LexiconValidationError(msg)

    return LexiconRegistry(bundles, default_language=default_language)
