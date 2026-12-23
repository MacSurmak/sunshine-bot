"""In-place `b_init` prior recalibration for precomputed `nicknames_space.npz`.

Responsibility:
    Recomputes the initial prior vector `b_init` inside an existing OpenCorpora
    `nicknames_space.npz` using ONLY the precomputed normalized embeddings `E`
    and CSLS hubness vector `r_k` (zero ML models, zero manual word dictionary).
    Positive anchors pull cozy/everyday/cute noun regions upward while negative
    anti-anchors push scientific, medical, bureaucratic, and pompous clusters
    into the deep tail of `base_logits`.

Invariants:
    - Preserves the full vocabulary and all `.npz` arrays except `b_init` and `meta_json`.
    - Pure numpy + stdlib; zero pickle (`allow_pickle=False`).
    - Atomic file replacement via `.tmp.npz` + `Path.replace`, with optional `.bak` backup.
    - Fails fast if too few anchors exist in the loaded space.

Dependencies:
    argparse, dataclasses, datetime, json, pathlib, shutil, sys, typing, numpy,
    bot_core.infrastructure.nicknames.sampler.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from bot_core.infrastructure.nicknames.sampler import (
    NicknameSpace,
    SamplerError,
    SamplerState,
    bounded_zscore,
    csls_against_index,
    load_nickname_space,
    make_sampler_config,
    sample_blind_shortlist,
)

DEFAULT_SPACE_PATH: Final[Path] = Path("data/nicknames_space.npz")
DEFAULT_NEG_ALPHA: Final[float] = 0.75
_LSE_SHARPNESS: Final[float] = 2.5
_EPS_STD: Final[float] = 1e-12
_MIN_POS_ANCHORS: Final[int] = 10
_MIN_NEG_ANCHORS: Final[int] = 5
_PREVIEW_TOP_N: Final[int] = 30
_PREVIEW_SAMPLE_SEED: Final[int] = 42

POSITIVE_ANCHORS: Final[tuple[str, ...]] = (
    # Group 1: cozy food & pastries
    "булочка",
    "пряник",
    "сырник",
    "зефирка",
    "оладушек",
    "пирожок",
    "коржик",
    "печенька",
    "ватрушка",
    "блинчик",
    "плюшка",
    "сушка",
    "крендель",
    "фисташка",
    "карамелька",
    "мармеладка",
    "круассан",
    "какао",
    # Group 2: cute & funny animals
    "выдра",
    "суслик",
    "капибара",
    "енот",
    "барсук",
    "пингвин",
    "синичка",
    "шмель",
    "ёжик",
    "белка",
    "лисичка",
    "хомячок",
    "тюлень",
    "сова",
    "утёнок",
    "кролик",
    "мышонок",
    "бобёр",
    # Group 3: cozy everyday trinkets
    "пуговка",
    "клубок",
    "кармашек",
    "тапочек",
    "плед",
    "фонарик",
    "варежка",
    "чашка",
    "кружка",
    "подушка",
    "шарфик",
    "носочек",
    "скрепка",
    "брошка",
    "ленточка",
    "коробочка",
    "открытка",
    "книжка",
    # Group 5 x 3 overlap: cozy playful words
    "кнопочка",
    "бусинка",
    "капелька",
    "крошка",
    "звёздочка",
    "искра",
    "непоседа",
    "егоза",
    "сонька",
    "пушистик",
    "мякиш",
    "улитка",
    # Touch of Group 8: fruits & veggies
    "мандарин",
    "тыква",
    "вишня",
    "горошина",
    "клубника",
    "персик",
    "груша",
    "редиска",
)

NEGATIVE_ANCHORS: Final[tuple[str, ...]] = (
    "фонон",
    "теломера",
    "апоптоз",
    "бикарбонат",
    "нефропатия",
    "гранулоцит",
    "космогония",
    "апофеоз",
    "логос",
    "аннуитет",
    "эон",
    "солитон",
    "пустула",
    "секретин",
    "ингибитор",
    "метаболизм",
    "диссертация",
    "конституция",
    "декларация",
    "амплитуда",
    "логарифм",
    "гипотеза",
    "инфляция",
    "дефицит",
    "патология",
    "синдром",
    "мокрота",
    "климакс",
)


@dataclass(frozen=True)
class AnchorMatch:
    """Resolved anchor indices and unmatched terms against a `NicknameSpace`."""

    matched_words: tuple[str, ...]
    matched_indices: tuple[int, ...]
    missing_words: tuple[str, ...]


@dataclass(frozen=True)
class RecalibrationReport:
    """Summary of an in-place `b_init` recalibration run."""

    space_path: Path
    backup_path: Path | None
    vocab_size: int
    pos_match: AnchorMatch
    neg_match: AnchorMatch
    neg_alpha: float
    top_words: tuple[tuple[str, float], ...]
    bottom_words: tuple[tuple[str, float], ...]
    cold_start_sample: tuple[str, ...]
    dry_run: bool


def resolve_anchors(space: NicknameSpace, anchors: Sequence[str]) -> AnchorMatch:
    """Maps anchor words to vocabulary indices via exact word match, then lemma fallback."""
    lemma_to_index: dict[str, int] = {}
    for idx, raw_lemma in enumerate(space.lemmas):
        lemma_key = str(raw_lemma).lower()
        if lemma_key not in lemma_to_index:
            lemma_to_index[lemma_key] = idx

    matched_words: list[str] = []
    matched_indices: list[int] = []
    missing_words: list[str] = []
    seen_indices: set[int] = set()

    for raw_anchor in anchors:
        key = raw_anchor.strip().lower()
        matched_idx = space.word_to_index.get(key)
        if matched_idx is None:
            matched_idx = lemma_to_index.get(key)
        if matched_idx is None:
            missing_words.append(key)
            continue
        if matched_idx in seen_indices:
            continue
        seen_indices.add(matched_idx)
        matched_words.append(str(space.words[matched_idx]))
        matched_indices.append(matched_idx)

    return AnchorMatch(
        matched_words=tuple(matched_words),
        matched_indices=tuple(matched_indices),
        missing_words=tuple(missing_words),
    )


def _anchor_lse_score(
    space: NicknameSpace,
    anchor_indices: tuple[int, ...],
) -> npt.NDArray[np.float32]:
    """Computes bounded z-scored CSLS LogSumExp attraction across anchor indices."""
    n_words = space.words.shape[0]
    terms = np.empty((len(anchor_indices), n_words), dtype=np.float64)
    for row, idx in enumerate(anchor_indices):
        csls = csls_against_index(space, idx).astype(np.float64)
        csls_std = float(np.std(csls))
        if csls_std > _EPS_STD:
            csls_z = (csls - float(np.mean(csls))) / csls_std
        else:
            csls_z = np.zeros_like(csls)
        terms[row] = _LSE_SHARPNESS * csls_z

    max_term = np.max(terms, axis=0)
    lse = max_term + np.log(np.sum(np.exp(terms - max_term[np.newaxis, :]), axis=0))
    return bounded_zscore(np.asarray(lse / _LSE_SHARPNESS, dtype=np.float32))


def compute_recalibrated_b_init(
    space: NicknameSpace,
    *,
    pos_indices: tuple[int, ...],
    neg_indices: tuple[int, ...],
    neg_alpha: float = DEFAULT_NEG_ALPHA,
    min_pos: int = _MIN_POS_ANCHORS,
    min_neg: int = _MIN_NEG_ANCHORS,
) -> npt.NDArray[np.float32]:
    """Computes new `b_init` prior from positive and negative anchor indices."""
    if len(pos_indices) < min_pos:
        msg = f"Too few positive anchors matched: {len(pos_indices)} < {min_pos}"
        raise SamplerError(msg)
    if len(neg_indices) < min_neg:
        msg = f"Too few negative anchors matched: {len(neg_indices)} < {min_neg}"
        raise SamplerError(msg)

    pos_score = _anchor_lse_score(space, pos_indices)
    neg_score = _anchor_lse_score(space, neg_indices)
    return np.asarray(pos_score - float(neg_alpha) * neg_score, dtype=np.float32)


def _build_preview_space(
    space: NicknameSpace,
    new_b_init: npt.NDArray[np.float32],
) -> NicknameSpace:
    return NicknameSpace(
        words=space.words,
        lemmas=space.lemmas,
        gender=space.gender,
        number=space.number,
        is_indeclinable=space.is_indeclinable,
        zipf=space.zipf,
        semantic=space.semantic,
        r_k=space.r_k,
        b_init=new_b_init,
        form_penalty=space.form_penalty,
        familiarity=space.familiarity,
        meta=space.meta,
        word_to_index=space.word_to_index,
    )


def recalibrate_space_file(
    space_path: Path,
    *,
    positive_anchors: Sequence[str] = POSITIVE_ANCHORS,
    negative_anchors: Sequence[str] = NEGATIVE_ANCHORS,
    neg_alpha: float = DEFAULT_NEG_ALPHA,
    dry_run: bool = False,
    create_backup: bool = True,
    min_pos: int = _MIN_POS_ANCHORS,
    min_neg: int = _MIN_NEG_ANCHORS,
) -> RecalibrationReport:
    """Recalibrates `b_init` inside `space_path` in place and returns a verification report."""
    space = load_nickname_space(space_path)
    pos_match = resolve_anchors(space, positive_anchors)
    neg_match = resolve_anchors(space, negative_anchors)
    new_b_init = compute_recalibrated_b_init(
        space,
        pos_indices=pos_match.matched_indices,
        neg_indices=neg_match.matched_indices,
        neg_alpha=neg_alpha,
        min_pos=min_pos,
        min_neg=min_neg,
    )

    order = np.argsort(new_b_init)
    top_n = min(_PREVIEW_TOP_N, order.shape[0])
    top_words = tuple(
        (str(space.words[int(i)]), float(new_b_init[int(i)])) for i in order[-top_n:][::-1]
    )
    bottom_words = tuple(
        (str(space.words[int(i)]), float(new_b_init[int(i)])) for i in order[:top_n]
    )

    preview_space = _build_preview_space(space, new_b_init)
    cold_state = SamplerState(
        shown_indices=(),
        shown_age_days=(),
        likes=(),
        dislikes=(),
        session_excluded=frozenset(),
    )
    sample_size = min(20, max(2, space.words.shape[0] // 2))
    half = sample_size // 2
    cfg = make_sampler_config(taste_count=half, explore_count=sample_size - half)
    cold_sample = sample_blind_shortlist(
        preview_space,
        cold_state,
        cfg,
        seed=_PREVIEW_SAMPLE_SEED,
    ).blind_words

    backup_path: Path | None = None
    if not dry_run:
        if create_backup:
            backup_path = space_path.with_suffix(f"{space_path.suffix}.bak")
            shutil.copy2(space_path, backup_path)

        updated_meta = dict(space.meta)
        updated_meta["b_init_recalibrated_at"] = datetime.now(tz=UTC).isoformat()
        updated_meta["b_init_pos_anchors"] = len(pos_match.matched_indices)
        updated_meta["b_init_neg_anchors"] = len(neg_match.matched_indices)
        updated_meta["b_init_neg_alpha"] = float(neg_alpha)
        meta_str = json.dumps(updated_meta, ensure_ascii=False)
        meta_arr = np.asarray(meta_str, dtype=f"<U{max(256, len(meta_str) + 16)}")

        tmp_path = space_path.with_name(f"{space_path.stem}.tmp.npz")
        with np.load(space_path, allow_pickle=False) as raw_data:
            np.savez(
                tmp_path,
                words=raw_data["words"],
                lemmas=raw_data["lemmas"],
                gender=raw_data["gender"],
                number=raw_data["number"],
                is_indeclinable=raw_data["is_indeclinable"],
                zipf=raw_data["zipf"],
                E=raw_data["E"],
                r_k=raw_data["r_k"],
                b_init=new_b_init,
                meta_json=meta_arr,
            )
        tmp_path.replace(space_path)

    return RecalibrationReport(
        space_path=space_path,
        backup_path=backup_path,
        vocab_size=int(space.words.shape[0]),
        pos_match=pos_match,
        neg_match=neg_match,
        neg_alpha=float(neg_alpha),
        top_words=top_words,
        bottom_words=bottom_words,
        cold_start_sample=cold_sample,
        dry_run=dry_run,
    )


def _format_report(report: RecalibrationReport) -> str:
    mode = "DRY-RUN" if report.dry_run else "WRITTEN"
    lines: list[str] = [
        f"[{mode}] {report.space_path} (vocab={report.vocab_size}, neg_alpha={report.neg_alpha:.2f})",
        f"Backup: {report.backup_path if report.backup_path is not None else 'none'}",
        (
            f"Positive anchors: {len(report.pos_match.matched_indices)} matched, "
            f"{len(report.pos_match.missing_words)} missing"
        ),
        (
            f"Negative anchors: {len(report.neg_match.matched_indices)} matched, "
            f"{len(report.neg_match.missing_words)} missing"
        ),
    ]
    if report.pos_match.missing_words:
        lines.append("Missing positive: " + ", ".join(report.pos_match.missing_words))
    if report.neg_match.missing_words:
        lines.append("Missing negative: " + ", ".join(report.neg_match.missing_words))
    lines.append("Top-30 b_init: " + ", ".join(f"{w} ({s:+.2f})" for w, s in report.top_words))
    lines.append("Bottom-30 b_init: " + ", ".join(f"{w} ({s:+.2f})" for w, s in report.bottom_words))
    lines.append("Cold-start sample: " + ", ".join(report.cold_start_sample))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for in-place `nicknames_space.npz` prior recalibration."""
    parser = argparse.ArgumentParser(
        description="Recalibrate b_init inside nicknames_space.npz in place."
    )
    parser.add_argument(
        "--space-path",
        type=Path,
        default=DEFAULT_SPACE_PATH,
        help="Path to nicknames_space.npz (default: data/nicknames_space.npz)",
    )
    parser.add_argument(
        "--neg-alpha",
        type=float,
        default=DEFAULT_NEG_ALPHA,
        help="Weight of negative anti-anchor repulsion in b_init (default: 0.75)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print diagnostics without overwriting the .npz file",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a .bak copy before overwriting",
    )
    args = parser.parse_args(argv)
    report = recalibrate_space_file(
        args.space_path,
        neg_alpha=args.neg_alpha,
        dry_run=args.dry_run,
        create_backup=not args.no_backup,
    )
    print(_format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
