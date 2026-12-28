"""Zero-idle-RAM on-demand OpenAI-compatible `/v1/embeddings` HTTP wrapper for llama-embedding.

Responsibility:
    Listens on HTTP with ~18 MB idle RAM (no model loaded in memory). On each
    `POST /v1/embeddings` request, invokes `llama-embedding` as a short-lived
    subprocess under a mutex with `--pooling last --embd-normalize 2
    --embd-separator <#sep#>`, parses L2-normalized embeddings, and returns a
    standard OpenAI `/v1/embeddings` JSON payload. When the subprocess exits,
    the Linux kernel immediately reclaims 100% of model RAM.

Invariants:
    - Pure Python stdlib; zero external dependencies.
    - All required environment variables are validated strictly at startup
      (zero silent defaults or fallbacks).
    - Serialized execution via a threading lock to prevent concurrent model loads.
    - Explicit `env` and `timeout` passed to `subprocess.run`.
    - Explicit `--embd-separator` prevents `llama-embedding` from splitting
      multi-line `Instruct:...\\nQuery:...` prompts on the default `\\n` separator.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

_LOCK: Final[threading.Lock] = threading.Lock()
_SUBPROCESS_TIMEOUT_SEC: Final[int] = 180
_MAX_BODY_BYTES: Final[int] = 1024 * 1024
_POOLING_MODE: Final[str] = "last"
_EMBD_SEPARATOR: Final[str] = "<#sep#>"
_CTX_SIZE: Final[str] = "512"


@dataclass(frozen=True)
class EmbedderConfig:
    """Validated startup configuration for the on-demand embedder server."""

    host: str
    port: int
    model_path: Path
    binary: str
    threads: int


def _require_env_str(name: str) -> str:
    if name not in os.environ:
        msg = f"Required environment variable '{name}' is not set"
        raise RuntimeError(msg)
    value = os.environ[name].strip()
    if not value:
        msg = f"Required environment variable '{name}' must not be empty"
        raise RuntimeError(msg)
    return value


def _require_env_int(name: str) -> int:
    raw = _require_env_str(name)
    value = int(raw)
    if value <= 0:
        msg = f"Environment variable '{name}' must be a positive integer, got {value}"
        raise RuntimeError(msg)
    return value


def load_embedder_config() -> EmbedderConfig:
    """Validates all required embedder environment variables at startup."""
    return EmbedderConfig(
        host=_require_env_str("EMBEDDER_HOST"),
        port=_require_env_int("EMBEDDER_PORT"),
        model_path=Path(_require_env_str("EMBEDDER_MODEL_PATH")),
        binary=_require_env_str("EMBEDDER_BIN"),
        threads=_require_env_int("EMBEDDER_THREADS"),
    )


def build_llama_embedding_cmd(
    *,
    binary: str,
    model_path: Path,
    threads: int,
    texts: Sequence[str],
) -> list[str]:
    """Builds the canonical batched `llama-embedding` command matching offline Q4_K_M space generation."""
    if not texts:
        msg = "texts must not be empty"
        raise ValueError(msg)
    for item in texts:
        if _EMBD_SEPARATOR in item:
            msg = f"Input text must not contain llama-embedding separator {_EMBD_SEPARATOR!r}"
            raise ValueError(msg)
    joined_prompt = _EMBD_SEPARATOR.join(texts)
    return [
        binary,
        "-m",
        str(model_path),
        "-t",
        str(threads),
        "-c",
        _CTX_SIZE,
        "-b",
        _CTX_SIZE,
        "-ub",
        _CTX_SIZE,
        "--pooling",
        _POOLING_MODE,
        "--embd-normalize",
        "2",
        "--embd-output-format",
        "json",
        "--embd-separator",
        _EMBD_SEPARATOR,
        "-p",
        joined_prompt,
    ]


type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None


def extract_vectors(raw_stdout: str) -> list[list[float]]:
    """Parses JSON embedding arrays from `llama-embedding --embd-output-format json` stdout."""
    start = raw_stdout.find("{")
    if start < 0:
        msg = "llama-embedding produced no JSON payload"
        raise ValueError(msg)
    payload: JsonValue
    payload, _ = json.JSONDecoder().raw_decode(raw_stdout, start)
    if not isinstance(payload, dict):
        msg = "Unexpected llama-embedding JSON format (missing 'data' list)"
        raise ValueError(msg)
    data_items = payload.get("data")
    if not isinstance(data_items, list):
        msg = "Unexpected llama-embedding JSON format (missing 'data' list)"
        raise ValueError(msg)
    vectors: list[list[float]] = []
    for item in data_items:
        if not isinstance(item, dict):
            msg = "Malformed item in llama-embedding 'data' list"
            raise ValueError(msg)
        raw_embedding = item.get("embedding")
        if not isinstance(raw_embedding, list):
            msg = "Malformed item in llama-embedding 'data' list"
            raise ValueError(msg)
        vec: list[float] = []
        for val in raw_embedding:
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                msg = "Non-numeric value in llama-embedding vector"
                raise ValueError(msg)
            vec.append(float(val))
        if not vec:
            msg = "Empty embedding vector returned by llama-embedding"
            raise ValueError(msg)
        vectors.append(vec)
    return vectors


def _embed_batch(*, cfg: EmbedderConfig, texts: Sequence[str]) -> tuple[str, list[list[float]]]:
    """Runs a single batched `llama-embedding` subprocess for all texts and immediately frees RAM."""
    if not cfg.model_path.is_file():
        msg = f"Embedding GGUF model not found at {cfg.model_path}"
        raise FileNotFoundError(msg)
    cmd = build_llama_embedding_cmd(
        binary=cfg.binary,
        model_path=cfg.model_path,
        threads=cfg.threads,
        texts=texts,
    )
    with _LOCK:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=_SUBPROCESS_TIMEOUT_SEC,
            env=dict(os.environ),
        )
    if proc.returncode != 0:
        stderr_tail = proc.stderr.strip()[-400:]
        msg = f"llama-embedding exited with code {proc.returncode}: {stderr_tail}"
        raise RuntimeError(msg)
    vectors = extract_vectors(proc.stdout)
    if len(vectors) != len(texts):
        msg = f"Expected {len(texts)} embedding vectors from llama-embedding, got {len(vectors)}"
        raise ValueError(msg)
    return cfg.model_path.name, vectors


class _EmbedderHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying immutable validated `EmbedderConfig`."""

    def __init__(self, server_address: tuple[str, int], cfg: EmbedderConfig) -> None:
        self.cfg = cfg
        super().__init__(server_address, _EmbedderHandler)


class _EmbedderHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler exposing `/health` and `/v1/embeddings`."""

    def _cfg(self) -> EmbedderConfig:
        if not isinstance(self.server, _EmbedderHTTPServer):
            msg = "Handler must run inside _EmbedderHTTPServer"
            raise TypeError(msg)
        return self.server.cfg

    def _send_json(
        self,
        status: HTTPStatus,
        payload: dict[str, str | bool | list[dict[str, str | int | list[float]]]],
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            model_path = self._cfg().model_path
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model_path": str(model_path),
                    "model_present": model_path.is_file(),
                    "pooling": _POOLING_MODE,
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    @staticmethod
    def _extract_input_texts(raw_input: JsonValue) -> tuple[list[str] | None, str]:
        if isinstance(raw_input, str):
            texts = [raw_input.strip()] if raw_input.strip() else []
        elif isinstance(raw_input, list):
            texts = []
            for item in raw_input:
                if not isinstance(item, str):
                    return None, "'input' must be string or list[str]"
                stripped = item.strip()
                if stripped:
                    texts.append(stripped)
        else:
            return None, "'input' must be string or list[str]"
        if not texts:
            return None, "'input' must not be empty"
        return texts, ""

    def _parse_texts(self) -> tuple[list[str] | None, str]:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None, "invalid content length"
        if content_length <= 0 or content_length > _MAX_BODY_BYTES:
            return None, "invalid content length"
        raw_body = self.rfile.read(content_length)
        try:
            body: JsonValue = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"invalid json: {exc}"
        raw_input: JsonValue = body.get("input") if isinstance(body, dict) else None
        return self._extract_input_texts(raw_input)

    def do_POST(self) -> None:
        if self.path != "/v1/embeddings":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        texts, err = self._parse_texts()
        if texts is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
            return
        try:
            model_name, vectors = _embed_batch(cfg=self._cfg(), texts=texts)
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
            return
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        data = [
            {"object": "embedding", "index": idx, "embedding": vec}
            for idx, vec in enumerate(vectors)
        ]
        self._send_json(
            HTTPStatus.OK,
            {"object": "list", "data": data, "model": model_name},
        )


def main() -> None:
    """Starts the zero-idle-RAM HTTP server after validating environment configuration."""
    cfg = load_embedder_config()
    server = _EmbedderHTTPServer((cfg.host, cfg.port), cfg)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
