"""Pure-numpy multi-modal nickname sampler (v3.1) over precomputed OpenCorpora `.npz`.

Responsibility:
    Loads the precomputed `nicknames_space.npz` artifact once at startup (zero pickle,
    zero runtime ML) and samples diversified blind shortlists combining reaction-calibrated
    taste matches (CSLS + LogSumExp + MMR) with fresh random exploration.

Invariants:
    - Zero runtime ML dependencies (`numpy` only).
    - `sample_blind_shortlist` shuffles taste and explore candidates and strips the
      `source` tag from the LLM-facing list while keeping `word -> source` for DB logging.
    - Strictly typed (`mypy --strict`) with immutable `MappingProxyType` lookup maps.

Dependencies:
    dataclasses, json, pathlib, types, typing, numpy, bot_core.domain.exceptions.

Extension Point:
    Tune `SamplerConfig` hyperparameters via `config.yaml` (`digest.taste_count`,
    `digest.explore_count`).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt

from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue

REQUIRED_SPACE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "words",
        "lemmas",
        "gender",
        "number",
        "is_indeclinable",
        "zipf",
        "E",
        "r_k",
        "b_init",
        "mu",
        "w_pca",
        "meta_json",
    }
)

GENDER_LABELS: Final[MappingProxyType[int, str]] = MappingProxyType(
    {
        0: "masc",
        1: "femn",
        2: "neut",
        3: "none",
    }
)
GENDER_TO_CODE: Final[MappingProxyType[str, int]] = MappingProxyType(
    {
        "masc": 0,
        "femn": 1,
        "neut": 2,
        "none": 3,
        "unknown": 3,
    }
)
NUMBER_LABELS: Final[MappingProxyType[int, str]] = MappingProxyType(
    {
        0: "sing",
        1: "plur",
    }
)

ABSTRACT_SUFFIXES: Final[tuple[str, ...]] = (
    "ость",
    "есть",
    "ение",
    "ание",
    "яние",
    "тие",
    "ция",
    "сия",
    "ство",
    "изм",
)

SOURCE_TASTE: Final[str] = "taste"
SOURCE_EXPLORE: Final[str] = "explore"

RATING_WEIGHTS: Final[MappingProxyType[str, float]] = MappingProxyType(
    {
        "1": 1.0,
        "2": 0.45,
        "3": 0.0,
        "4": 0.45,
        "5": 1.0,
    }
)

_EPS_STD: Final[float] = 1e-12
_MIN_EXP_WEIGHT: Final[float] = 1e-6
_TANH_SCALE: Final[float] = 2.0
_LSE_SHARPNESS: Final[float] = 2.5
_RECENT_WINDOW_DAYS: Final[float] = 180.0
_PREFERRED_MAX_LEN: Final[int] = 10
_LONG_WORD_STEP_PENALTY: Final[float] = 0.30
_ABSTRACT_SUFFIX_PENALTY: Final[float] = 1.30
_FAMILIARITY_CENTER_ZIPF: Final[float] = 2.65
_FAMILIARITY_SIGMA_ZIPF: Final[float] = 0.75


class SamplerError(BotCoreError):
    """Raised when space loading or shortlist sampling fails."""


@dataclass(frozen=True)
class NicknameSpace:
    """In-memory precomputed Russian noun embedding space loaded from `.npz`."""

    words: npt.NDArray[np.str_]
    lemmas: npt.NDArray[np.str_]
    gender: npt.NDArray[np.int8]
    number: npt.NDArray[np.int8]
    is_indeclinable: npt.NDArray[np.bool_]
    zipf: npt.NDArray[np.float32]
    semantic: npt.NDArray[np.float32]
    r_k: npt.NDArray[np.float32]
    b_init: npt.NDArray[np.float32]
    mu: npt.NDArray[np.float32]
    w_pca: npt.NDArray[np.float32]
    form_penalty: npt.NDArray[np.float32]
    familiarity: npt.NDArray[np.float32]
    meta: MappingProxyType[str, str | int | float]
    word_to_index: MappingProxyType[str, int]


@dataclass(frozen=True)
class ReactionRecord:
    """Weighted historical user reaction on a specific dictionary word index."""

    word_index: int
    weight: float
    age_days: float


@dataclass(frozen=True)
class SamplerState:
    """Snapshot of shown history, likes/dislikes, and temporary cooldown exclusions."""

    shown_indices: tuple[int, ...]
    shown_age_days: tuple[float, ...]
    likes: tuple[ReactionRecord, ...]
    dislikes: tuple[ReactionRecord, ...]
    session_excluded: frozenset[int]


@dataclass(frozen=True)
class SamplerConfig:
    """Hyperparameters controlling taste attraction, exploration, and MMR diversity."""

    prior_weight: float
    prior_floor_ratio: float
    prior_decay_reactions: float
    like_weight: float
    dislike_weight: float
    familiarity_weight: float
    repulsion_weight: float
    form_penalty_weight: float
    tau_like_days: float
    tau_dislike_days: float
    tau_repulsion_days: float
    taste_top_k: int
    taste_pool_size: int
    taste_count: int
    taste_temperature: float
    explore_top_k: int
    explore_pool_size: int
    explore_count: int
    explore_temperature: float
    lambda_mmr: float


@dataclass(frozen=True)
class CandidateResult:
    """Single sampled Russian noun candidate with metadata and scoring breakdown."""

    index: int
    word: str
    lemma: str
    gender: str
    number: str
    is_indeclinable: bool
    zipf: float
    source: str
    final_logit: float
    prior_score: float
    taste_score: float


@dataclass(frozen=True)
class BlindShortlist:
    """Shuffled LLM-facing shortlist plus hidden `word -> source` mapping for DB telemetry."""

    candidates: tuple[CandidateResult, ...]
    blind_words: tuple[str, ...]
    source_by_word: MappingProxyType[str, str]


def make_sampler_config(
    *,
    taste_count: int = 15,
    explore_count: int = 15,
) -> SamplerConfig:
    """Creates canonical v3.1 hyperparameters scaled to the requested shortlist split."""
    pool_size = max(80, max(taste_count, explore_count) * 4)
    return SamplerConfig(
        prior_weight=1.60,
        prior_floor_ratio=0.40,
        prior_decay_reactions=30.0,
        like_weight=1.25,
        dislike_weight=1.30,
        familiarity_weight=0.40,
        repulsion_weight=1.40,
        form_penalty_weight=1.10,
        tau_like_days=45.0,
        tau_dislike_days=90.0,
        tau_repulsion_days=14.0,
        taste_top_k=max(220, pool_size * 3),
        taste_pool_size=pool_size,
        taste_count=taste_count,
        taste_temperature=0.35,
        explore_top_k=max(2500, pool_size * 10),
        explore_pool_size=pool_size,
        explore_count=explore_count,
        explore_temperature=0.45,
        lambda_mmr=0.45,
    )


def _compute_form_penalty(words: npt.NDArray[np.str_]) -> npt.NDArray[np.float32]:
    penalties = np.zeros(words.shape[0], dtype=np.float32)
    for idx, raw_w in enumerate(words):
        word = str(raw_w)
        pen = 0.0
        if len(word) > _PREFERRED_MAX_LEN:
            pen += _LONG_WORD_STEP_PENALTY * float(len(word) - _PREFERRED_MAX_LEN)
        if word.endswith(ABSTRACT_SUFFIXES):
            pen += _ABSTRACT_SUFFIX_PENALTY
        penalties[idx] = float(pen)
    return penalties


def compute_familiarity(zipf: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Gaussian bell curve peaking at vivid rare-but-known Zipf values and penalizing clichés."""
    z = (zipf - _FAMILIARITY_CENTER_ZIPF) / _FAMILIARITY_SIGMA_ZIPF
    bell = 2.0 * np.exp(-0.5 * z * z) - 1.0
    return np.asarray(bell, dtype=np.float32)


def _validate_projection_params(
    *,
    mu: npt.NDArray[np.float32],
    w_pca: npt.NDArray[np.float32],
    semantic_dim: int,
) -> None:
    if mu.ndim != 1 or w_pca.ndim != _EXPECTED_VECTOR_NDIM:
        msg = f"Invalid projection shapes: mu={mu.shape}, w_pca={w_pca.shape}"
        raise SamplerError(msg)
    if w_pca.shape[0] != mu.shape[0] or w_pca.shape[1] != semantic_dim:
        msg = (
            f"Projection matrix w_pca shape {w_pca.shape} does not match "
            f"mu ({mu.shape[0]}) -> semantic ({semantic_dim})"
        )
        raise SamplerError(msg)
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(w_pca)):
        msg = "Non-finite values in mu or w_pca inside nicknames_space.npz"
        raise SamplerError(msg)


def load_nickname_space(path: Path) -> NicknameSpace:
    """Loads `nicknames_space.npz` strictly without pickle."""
    if not path.is_file():
        msg = f"Nickname space file does not exist: {path}"
        raise SamplerError(msg)
    with np.load(path, allow_pickle=False) as data:
        missing = REQUIRED_SPACE_KEYS.difference(data.files)
        if missing:
            msg = f"Missing keys in {path}: {sorted(missing)}"
            raise SamplerError(msg)
        words = np.asarray(data["words"], dtype=str)
        lemmas = np.asarray(data["lemmas"], dtype=str)
        gender = np.asarray(data["gender"], dtype=np.int8)
        number = np.asarray(data["number"], dtype=np.int8)
        is_indeclinable = np.asarray(data["is_indeclinable"], dtype=np.bool_)
        zipf = np.asarray(data["zipf"], dtype=np.float32)
        semantic = np.asarray(data["E"], dtype=np.float32)
        r_k = np.asarray(data["r_k"], dtype=np.float32)
        b_init = np.asarray(data["b_init"], dtype=np.float32)
        mu = np.asarray(data["mu"], dtype=np.float32)
        w_pca = np.asarray(data["w_pca"], dtype=np.float32)
        meta_raw = str(data["meta_json"].item())

    parsed_meta: JsonValue = json.loads(meta_raw)
    if not isinstance(parsed_meta, dict):
        msg = "meta_json inside nicknames_space.npz must decode to a JSON object"
        raise SamplerError(msg)
    meta_scalars: dict[str, str | int | float] = {
        k: v
        for k, v in parsed_meta.items()
        if isinstance(v, (str, int, float)) and not isinstance(v, bool)
    }
    n_words = words.shape[0]
    if semantic.shape[0] != n_words or r_k.shape[0] != n_words or b_init.shape[0] != n_words:
        msg = "Mismatched array lengths inside nicknames_space.npz"
        raise SamplerError(msg)
    _validate_projection_params(mu=mu, w_pca=w_pca, semantic_dim=int(semantic.shape[1]))

    word_to_index = MappingProxyType({str(w): idx for idx, w in enumerate(words)})
    return NicknameSpace(
        words=words,
        lemmas=lemmas,
        gender=gender,
        number=number,
        is_indeclinable=is_indeclinable,
        zipf=zipf,
        semantic=semantic,
        r_k=r_k,
        b_init=b_init,
        mu=mu,
        w_pca=w_pca,
        form_penalty=_compute_form_penalty(words),
        familiarity=compute_familiarity(zipf),
        meta=MappingProxyType(meta_scalars),
        word_to_index=word_to_index,
    )


def bounded_zscore(values: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    mean_v = float(np.mean(values))
    std_v = float(np.std(values))
    if std_v <= _EPS_STD:
        return np.zeros_like(values, dtype=np.float32)
    z = (values - mean_v) / std_v
    return np.asarray(np.tanh(z / _TANH_SCALE), dtype=np.float32)


def csls_against_index(space: NicknameSpace, anchor_idx: int) -> npt.NDArray[np.float32]:
    sims = space.semantic @ space.semantic[anchor_idx]
    return np.asarray(2.0 * sims - space.r_k - float(space.r_k[anchor_idx]), dtype=np.float32)


def _multimodal_attraction(
    space: NicknameSpace,
    records: tuple[ReactionRecord, ...],
    tau_days: float,
) -> npt.NDArray[np.float32]:
    n_words = space.words.shape[0]
    if not records:
        return np.zeros(n_words, dtype=np.float32)

    peak_weight = min(1.0, max(rec.weight for rec in records))
    if peak_weight <= 0.0:
        return np.zeros(n_words, dtype=np.float32)

    terms = np.empty((len(records), n_words), dtype=np.float64)
    for row, rec in enumerate(records):
        w = max(rec.weight * float(np.exp(-rec.age_days / tau_days)), _MIN_EXP_WEIGHT)
        csls = csls_against_index(space, rec.word_index).astype(np.float64)
        csls_std = float(np.std(csls))
        if csls_std > _EPS_STD:
            csls_z = (csls - float(np.mean(csls))) / csls_std
        else:
            csls_z = np.zeros_like(csls)
        terms[row] = _LSE_SHARPNESS * csls_z + np.log(w)

    max_term = np.max(terms, axis=0)
    lse = max_term + np.log(np.sum(np.exp(terms - max_term[np.newaxis, :]), axis=0))
    return np.asarray(
        peak_weight * bounded_zscore(np.asarray(lse / _LSE_SHARPNESS, dtype=np.float32)),
        dtype=np.float32,
    )


def _compute_repulsion(
    space: NicknameSpace,
    state: SamplerState,
    cfg: SamplerConfig,
) -> npt.NDArray[np.float32]:
    n_words = space.words.shape[0]
    if not state.shown_indices:
        return np.zeros(n_words, dtype=np.float32)

    shown_arr = np.asarray(state.shown_indices, dtype=np.int64)
    age_arr = np.asarray(state.shown_age_days, dtype=np.float32)
    decays = np.asarray(np.exp(-age_arr / cfg.tau_repulsion_days), dtype=np.float32)
    sims = space.semantic @ space.semantic[shown_arr].T
    pos_sims = np.maximum(sims, 0.0)
    return np.asarray((pos_sims * pos_sims) @ decays, dtype=np.float32)


def _build_eligible_mask(space: NicknameSpace, state: SamplerState) -> npt.NDArray[np.bool_]:
    eligible = np.ones(space.words.shape[0], dtype=np.bool_)
    for idx in state.session_excluded:
        eligible[idx] = False
    for idx, age in zip(state.shown_indices, state.shown_age_days, strict=True):
        if age < _RECENT_WINDOW_DAYS:
            eligible[idx] = False
    return eligible


def _truncate_top_k(
    candidate_indices: npt.NDArray[np.int64],
    scores: npt.NDArray[np.float32],
    top_k: int,
) -> npt.NDArray[np.int64]:
    if candidate_indices.shape[0] <= top_k:
        return candidate_indices
    cand_scores = scores[candidate_indices]
    part = np.argpartition(cand_scores, -top_k)[-top_k:]
    return np.asarray(candidate_indices[part], dtype=np.int64)


def _softmax_sample_pool(
    indices: npt.NDArray[np.int64],
    logits: npt.NDArray[np.float32],
    pool_size: int,
    temperature: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.int64]:
    scores = logits[indices].astype(np.float64)
    scaled = (scores - np.max(scores)) / temperature
    exp_s = np.exp(scaled)
    probs = exp_s / np.sum(exp_s)
    actual_pool = min(pool_size, indices.shape[0])
    chosen = rng.choice(indices.shape[0], size=actual_pool, replace=False, p=probs)
    return np.asarray(indices[chosen], dtype=np.int64)


def _mmr_select_with_existing(
    space: NicknameSpace,
    pool_indices: npt.NDArray[np.int64],
    pool_logits: npt.NDArray[np.float32],
    *,
    count: int,
    lambda_mmr: float,
    already_selected: list[int],
) -> list[int]:
    if pool_indices.shape[0] == 0 or count <= 0:
        return []
    if pool_indices.shape[0] <= count:
        order = np.argsort(pool_logits)[::-1]
        return [int(pool_indices[int(i)]) for i in order]

    pool_sem = space.semantic[pool_indices]
    rel_norm = bounded_zscore(pool_logits)
    available = np.ones(pool_indices.shape[0], dtype=np.bool_)
    selected_global: list[int] = []

    if already_selected:
        existing_sem = space.semantic[np.asarray(already_selected, dtype=np.int64)]
        max_sim = np.max(pool_sem @ existing_sem.T, axis=1)
    else:
        first_local = int(np.argmax(rel_norm))
        selected_global.append(int(pool_indices[first_local]))
        available[first_local] = False
        max_sim = pool_sem @ pool_sem[first_local]

    while len(selected_global) < count and bool(np.any(available)):
        mmr_scores = lambda_mmr * rel_norm - (1.0 - lambda_mmr) * max_sim
        mmr_scores[~available] = -np.inf
        best_local = int(np.argmax(mmr_scores))
        selected_global.append(int(pool_indices[best_local]))
        available[best_local] = False
        new_sim = pool_sem @ pool_sem[best_local]
        max_sim = np.maximum(max_sim, new_sim)

    return selected_global


def sample_blind_shortlist(
    space: NicknameSpace,
    state: SamplerState,
    cfg: SamplerConfig,
    seed: int,
) -> BlindShortlist:
    """Samples `taste_count + explore_count` candidates and shuffles them blindly."""
    rng = np.random.default_rng(seed)

    total_reactions = len(state.likes) + len(state.dislikes)
    decay = float(np.exp(-float(total_reactions) / cfg.prior_decay_reactions))
    eff_prior_w = cfg.prior_weight * (
        cfg.prior_floor_ratio + (1.0 - cfg.prior_floor_ratio) * decay
    )
    prior_term = np.asarray(eff_prior_w * bounded_zscore(space.b_init), dtype=np.float32)

    like_term = np.asarray(
        cfg.like_weight * _multimodal_attraction(space, state.likes, cfg.tau_like_days),
        dtype=np.float32,
    )
    dislike_term = np.asarray(
        cfg.dislike_weight * _multimodal_attraction(space, state.dislikes, cfg.tau_dislike_days),
        dtype=np.float32,
    )
    taste_term = np.asarray(like_term - dislike_term, dtype=np.float32)
    repulsion = _compute_repulsion(space, state, cfg)

    base_logits = np.asarray(
        prior_term
        + cfg.familiarity_weight * space.familiarity
        - dislike_term
        - cfg.repulsion_weight * repulsion
        - cfg.form_penalty_weight * space.form_penalty,
        dtype=np.float32,
    )
    taste_logits = np.asarray(base_logits + like_term, dtype=np.float32)

    eligible_mask = _build_eligible_mask(space, state)
    eligible_idx = np.flatnonzero(eligible_mask)
    total_needed = cfg.taste_count + cfg.explore_count
    if eligible_idx.shape[0] < total_needed:
        msg = "Not enough eligible words left in nickname vocabulary"
        raise SamplerError(msg)

    selected_taste: list[int] = []
    if cfg.taste_count > 0:
        taste_domain = _truncate_top_k(eligible_idx, taste_logits, cfg.taste_top_k)
        taste_pool = _softmax_sample_pool(
            taste_domain,
            taste_logits,
            cfg.taste_pool_size,
            cfg.taste_temperature,
            rng,
        )
        selected_taste = _mmr_select_with_existing(
            space,
            taste_pool,
            taste_logits[taste_pool],
            count=cfg.taste_count,
            lambda_mmr=cfg.lambda_mmr,
            already_selected=[],
        )

    explore_target = total_needed - len(selected_taste)
    explore_mask = eligible_mask.copy()
    for idx in selected_taste:
        explore_mask[idx] = False
    explore_idx = np.flatnonzero(explore_mask)
    explore_domain = _truncate_top_k(explore_idx, base_logits, cfg.explore_top_k)
    explore_pool = _softmax_sample_pool(
        explore_domain,
        base_logits,
        cfg.explore_pool_size,
        cfg.explore_temperature,
        rng,
    )
    selected_explore = _mmr_select_with_existing(
        space,
        explore_pool,
        base_logits[explore_pool],
        count=explore_target,
        lambda_mmr=cfg.lambda_mmr,
        already_selected=selected_taste,
    )

    candidates: list[CandidateResult] = []
    for idx in selected_taste:
        candidates.append(
            _build_candidate(space, idx, source=SOURCE_TASTE, logits=taste_logits, prior_term=prior_term, taste_term=taste_term)
        )
    for idx in selected_explore:
        candidates.append(
            _build_candidate(space, idx, source=SOURCE_EXPLORE, logits=base_logits, prior_term=prior_term, taste_term=taste_term)
        )

    perm = rng.permutation(len(candidates))
    shuffled = tuple(candidates[int(i)] for i in perm)
    blind_words = tuple(cand.word for cand in shuffled)
    source_map = MappingProxyType({cand.word: cand.source for cand in shuffled})
    return BlindShortlist(
        candidates=shuffled,
        blind_words=blind_words,
        source_by_word=source_map,
    )


def _build_candidate(
    space: NicknameSpace,
    idx: int,
    *,
    source: str,
    logits: npt.NDArray[np.float32],
    prior_term: npt.NDArray[np.float32],
    taste_term: npt.NDArray[np.float32],
) -> CandidateResult:
    return CandidateResult(
        index=idx,
        word=str(space.words[idx]),
        lemma=str(space.lemmas[idx]),
        gender=GENDER_LABELS[int(space.gender[idx])],
        number=NUMBER_LABELS[int(space.number[idx])],
        is_indeclinable=bool(space.is_indeclinable[idx]),
        zipf=float(space.zipf[idx]),
        source=source,
        final_logit=float(logits[idx]),
        prior_score=float(prior_term[idx]),
        taste_score=float(taste_term[idx]),
    )


_OOV_ZIPF: Final[float] = 0.0
_MIN_VECTOR_NORM: Final[float] = 1e-12
_EXPECTED_VECTOR_NDIM: Final[int] = 2


def format_embedding_prompts(space: NicknameSpace, words: Sequence[str]) -> list[str]:
    """Formats OOV words using the exact `instruction_template` stored in `space.meta`."""
    template = space.meta.get("instruction_template")
    if not isinstance(template, str) or "{word}" not in template:
        msg = "nicknames_space.npz meta_json is missing a valid 'instruction_template' with '{word}'"
        raise SamplerError(msg)
    return [template.format(word=word.strip().lower()) for word in words]


def project_raw_embeddings(
    *,
    raw_vectors: npt.NDArray[np.float32],
    mu: npt.NDArray[np.float32],
    w_pca: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Projects raw L2-normalized embeddings into the ABTT+PCA whitened semantic space."""
    if raw_vectors.ndim != _EXPECTED_VECTOR_NDIM:
        msg = f"Expected 2D raw_vectors matrix, got shape {raw_vectors.shape}"
        raise SamplerError(msg)
    if raw_vectors.shape[1] != mu.shape[0]:
        msg = (
            f"Raw embedding dim mismatch: space mu has {mu.shape[0]}, "
            f"got {raw_vectors.shape[1]}"
        )
        raise SamplerError(msg)
    if not np.all(np.isfinite(raw_vectors)):
        msg = "Non-finite values in raw embedding vectors"
        raise SamplerError(msg)
    centered = raw_vectors.astype(np.float64) - mu.astype(np.float64)[np.newaxis, :]
    projected = centered @ w_pca.astype(np.float64)
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    if np.any(norms < _MIN_VECTOR_NORM):
        msg = "Zero-norm projected embedding vector"
        raise SamplerError(msg)
    return np.asarray(projected / norms, dtype=np.float32)


def _resolve_csls_k(space: NicknameSpace) -> int:
    raw_k = space.meta.get("csls_k")
    if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k <= 0:
        msg = f"nicknames_space.npz meta_json is missing a positive integer 'csls_k' (got {raw_k!r})"
        raise SamplerError(msg)
    return raw_k


def append_words_to_space_file(
    *,
    path: Path,
    space: NicknameSpace,
    new_words: Sequence[str],
    raw_vectors: npt.NDArray[np.float32],
    genders: Sequence[str] | None = None,
) -> NicknameSpace:
    """Projects raw OOV embeddings via `(raw - mu) @ w_pca` and appends them atomically to `.npz`."""
    if raw_vectors.ndim != _EXPECTED_VECTOR_NDIM or raw_vectors.shape[0] != len(new_words):
        msg = (
            f"raw_vectors shape {raw_vectors.shape} does not match "
            f"{len(new_words)} words"
        )
        raise SamplerError(msg)
    if genders is not None and len(genders) != len(new_words):
        msg = f"genders length {len(genders)} does not match {len(new_words)} words"
        raise SamplerError(msg)
    if raw_vectors.shape[1] != space.mu.shape[0]:
        msg = (
            f"Raw embedding dim mismatch: space expects {space.mu.shape[0]}, "
            f"got {raw_vectors.shape[1]}"
        )
        raise SamplerError(msg)

    filtered_words: list[str] = []
    filtered_indices: list[int] = []
    filtered_gender_codes: list[int] = []
    seen_new: set[str] = set()
    for idx, raw_word in enumerate(new_words):
        lemma = raw_word.strip().lower()
        if not lemma or lemma in space.word_to_index or lemma in seen_new:
            continue
        seen_new.add(lemma)
        filtered_words.append(lemma)
        filtered_indices.append(idx)
        raw_gender = genders[idx].strip().lower() if genders is not None else "unknown"
        filtered_gender_codes.append(GENDER_TO_CODE.get(raw_gender, 3))

    if not filtered_words:
        return space

    selected_raw = np.asarray(raw_vectors[filtered_indices], dtype=np.float32)
    projected_f32 = project_raw_embeddings(
        raw_vectors=selected_raw,
        mu=space.mu,
        w_pca=space.w_pca,
    )
    added_e_f16 = projected_f32.astype(np.float16)
    added_e = added_e_f16.astype(np.float32)

    sims = added_e @ space.semantic.T
    k = min(_resolve_csls_k(space), int(space.semantic.shape[0]))
    top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
    row_arange = np.arange(len(filtered_words))[:, np.newaxis]
    top_sims = sims[row_arange, top_idx]
    added_rk = np.mean(top_sims, axis=1, dtype=np.float64).astype(np.float32)
    added_b_init = np.mean(space.b_init[top_idx], axis=1, dtype=np.float64).astype(np.float32)

    n_add = len(filtered_words)
    added_words_arr = np.asarray(filtered_words, dtype=str)
    words = np.concatenate([space.words, added_words_arr])
    lemmas = np.concatenate([space.lemmas, added_words_arr])
    gender = np.concatenate([space.gender, np.asarray(filtered_gender_codes, dtype=np.int8)])
    number = np.concatenate([space.number, np.zeros(n_add, dtype=np.int8)])
    is_indeclinable = np.concatenate([space.is_indeclinable, np.zeros(n_add, dtype=np.bool_)])
    zipf = np.concatenate([space.zipf, np.full(n_add, _OOV_ZIPF, dtype=np.float32)])
    semantic = np.vstack([space.semantic, added_e]).astype(np.float32)
    r_k = np.concatenate([space.r_k, added_rk]).astype(np.float32)
    b_init = np.concatenate([space.b_init, added_b_init]).astype(np.float32)

    meta_dict: dict[str, str | int | float] = dict(space.meta)
    meta_dict["vocab_size"] = int(words.shape[0])
    meta_json_str = json.dumps(meta_dict, ensure_ascii=False)

    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        words=words,
        lemmas=lemmas,
        gender=gender,
        number=number,
        is_indeclinable=is_indeclinable,
        zipf=zipf.astype(np.float16),
        E=semantic.astype(np.float16),
        r_k=r_k,
        b_init=b_init,
        mu=space.mu.astype(np.float32),
        w_pca=space.w_pca.astype(np.float32),
        meta_json=np.asarray(meta_json_str),
    )
    tmp_path.replace(path)

    word_to_index = MappingProxyType({str(w): idx for idx, w in enumerate(words)})
    return NicknameSpace(
        words=words,
        lemmas=lemmas,
        gender=gender,
        number=number,
        is_indeclinable=is_indeclinable,
        zipf=zipf,
        semantic=semantic,
        r_k=r_k,
        b_init=b_init,
        mu=space.mu,
        w_pca=space.w_pca,
        form_penalty=_compute_form_penalty(words),
        familiarity=compute_familiarity(zipf),
        meta=MappingProxyType(meta_dict),
        word_to_index=word_to_index,
    )


class NicknameSpaceStore:
    """Thread-safe holder around `NicknameSpace` supporting atomic live `.npz` appends."""

    def __init__(self, *, path: Path, space: NicknameSpace) -> None:
        self._path = path
        self._space = space
        self._lock = asyncio.Lock()

    @property
    def space(self) -> NicknameSpace:
        """Returns the current immutable `NicknameSpace` snapshot."""
        return self._space

    @property
    def path(self) -> Path:
        """Returns the backing `.npz` file path."""
        return self._path

    async def append_words(
        self,
        words: Sequence[str],
        raw_vectors: npt.NDArray[np.float32],
        *,
        genders: Sequence[str] | None = None,
    ) -> int:
        """Atomically projects raw vectors, appends new words to `.npz`, and hot-swaps space."""
        async with self._lock:
            before = int(self._space.words.shape[0])
            updated = await asyncio.to_thread(
                append_words_to_space_file,
                path=self._path,
                space=self._space,
                new_words=words,
                raw_vectors=raw_vectors,
                genders=genders,
            )
            self._space = updated
            return int(updated.words.shape[0]) - before
