"""Async HTTP client for the on-demand OpenAI-compatible `/v1/embeddings` endpoint.

Responsibility:
    Requests L2-normalized raw embeddings for out-of-vocabulary pet names from
    the on-demand local `embedder` sidecar (or any OpenAI-compatible
    `/v1/embeddings` gateway), validating dimensions and failing fast on
    transport/protocol errors.

Invariants:
    - Reuses the application-scoped `httpx.AsyncClient` without spawning new pools.
    - Returns float32 L2-normalized matrices of shape `(len(texts), dim)`.
    - Zero silent fallbacks; raises `EmbedderError` on any HTTP/JSON/shape mismatch.

Dependencies:
    collections.abc, httpx, numpy, bot_core.domain.exceptions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import httpx
import numpy as np
import numpy.typing as npt

from bot_core.domain.exceptions import BotCoreError
from bot_core.domain.formatting import JsonValue

_DEFAULT_TIMEOUT_SEC: Final[float] = 180.0
_MIN_NORM: Final[float] = 1e-12
_HTTP_OK: Final[int] = 200
_EXPECTED_NDIM: Final[int] = 2


class EmbedderError(BotCoreError):
    """Raised when the on-demand embedding endpoint fails or returns invalid vectors."""


def _parse_embedding_rows(payload: JsonValue, expected_count: int) -> list[list[float]]:
    """Extracts and validates float embedding rows from an OpenAI-style JSON payload."""
    if not isinstance(payload, dict):
        msg = "Embedder JSON payload missing 'data' list"
        raise EmbedderError(msg)
    items = payload.get("data")
    if not isinstance(items, list):
        msg = "Embedder JSON payload missing 'data' list"
        raise EmbedderError(msg)
    if len(items) != expected_count:
        msg = f"Embedder returned {len(items)} vectors for {expected_count} inputs"
        raise EmbedderError(msg)

    rows: list[list[float]] = []
    for item in items:
        if not isinstance(item, dict):
            msg = "Embedder item missing 'embedding' list"
            raise EmbedderError(msg)
        raw_vec = item.get("embedding")
        if not isinstance(raw_vec, list) or not raw_vec:
            msg = "Embedder item missing 'embedding' list"
            raise EmbedderError(msg)
        vec_floats: list[float] = []
        for v in raw_vec:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                msg = "Embedder vector must be a non-empty list of numbers"
                raise EmbedderError(msg)
            vec_floats.append(float(v))
        rows.append(vec_floats)
    return rows


def _normalize_embedding_matrix(
    rows: list[list[float]],
    *,
    expected_dim: int | None,
) -> npt.NDArray[np.float32]:
    """Converts validated rows into an L2-normalized 2D float32 matrix."""
    matrix = np.asarray(rows, dtype=np.float32)
    if matrix.ndim != _EXPECTED_NDIM:
        msg = f"Expected 2D embedding matrix, got shape {matrix.shape}"
        raise EmbedderError(msg)
    if expected_dim is not None and matrix.shape[1] != expected_dim:
        msg = f"Embedder returned dim {matrix.shape[1]}, expected {expected_dim}"
        raise EmbedderError(msg)

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms < _MIN_NORM) or not np.all(np.isfinite(matrix)):
        msg = "Embedder returned a zero-norm or non-finite embedding vector"
        raise EmbedderError(msg)
    return np.asarray(matrix / norms, dtype=np.float32)


class EmbedderClient:
    """Async client calling an OpenAI-compatible `/v1/embeddings` endpoint."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        endpoint_url: str,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self._http = http_client
        self._endpoint_url = endpoint_url.strip()
        self._timeout_sec = timeout_sec

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        expected_dim: int | None = None,
    ) -> npt.NDArray[np.float32]:
        """Returns an L2-normalized `(len(texts), dim)` float32 embedding matrix."""
        cleaned = [item.strip() for item in texts if item.strip()]
        if not cleaned:
            msg = "embed_texts requires at least one non-empty string"
            raise EmbedderError(msg)

        try:
            response = await self._http.post(
                self._endpoint_url,
                json={"input": cleaned},
                timeout=self._timeout_sec,
            )
        except httpx.HTTPError as exc:
            msg = f"Embedder request to '{self._endpoint_url}' failed: {exc}"
            raise EmbedderError(msg) from exc

        if response.status_code != _HTTP_OK:
            snippet = response.text.strip()[:300]
            msg = f"Embedder returned HTTP {response.status_code}: {snippet}"
            raise EmbedderError(msg)

        try:
            payload: JsonValue = response.json()
        except ValueError as exc:
            msg = f"Embedder returned invalid JSON: {exc}"
            raise EmbedderError(msg) from exc

        rows = _parse_embedding_rows(payload, len(cleaned))
        return _normalize_embedding_matrix(rows, expected_dim=expected_dim)
