"""Zero-idle-RAM on-demand OpenAI-compatible `/v1/embeddings` HTTP wrapper for llama-embedding.

Responsibility:
    Listens on HTTP with ~18 MB idle RAM (no model loaded in memory). On each
    `POST /v1/embeddings` request, invokes `llama-embedding` as a short-lived
    subprocess under a mutex, parses L2-normalized embeddings, and returns a
    standard OpenAI `/v1/embeddings` JSON payload. When the subprocess exits,
    the Linux kernel immediately reclaims 100% of model RAM.

Invariants:
    - Pure Python stdlib; zero external dependencies.
    - Serialized execution via a threading lock to prevent concurrent model loads.
    - Explicit `env` and `timeout` passed to `subprocess.run`.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

_LOCK: Final[threading.Lock] = threading.Lock()
_SUBPROCESS_TIMEOUT_SEC: Final[int] = 180
_MAX_BODY_BYTES: Final[int] = 1024 * 1024


def _env_str(name: str, default: str) -> str:
    if name not in os.environ:
        return default
    value = os.environ[name].strip()
    return value if value else default


def _env_int(name: str, default: int) -> int:
    if name not in os.environ:
        return default
    raw = os.environ[name].strip()
    return int(raw) if raw else default


def _extract_vectors(raw_stdout: str) -> list[list[float]]:
    """Parses JSON embedding arrays from `llama-embedding --embd-output-format json` stdout."""
    start = raw_stdout.find("{")
    if start < 0:
        msg = "llama-embedding produced no JSON payload"
        raise ValueError(msg)
    payload = json.loads(raw_stdout[start:])
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        msg = "Unexpected llama-embedding JSON format (missing 'data' list)"
        raise ValueError(msg)
    vectors: list[list[float]] = []
    for item in payload["data"]:
        if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
            msg = "Malformed item in llama-embedding 'data' list"
            raise ValueError(msg)
        vec = [float(val) for val in item["embedding"]]
        if not vec:
            msg = "Empty embedding vector returned by llama-embedding"
            raise ValueError(msg)
        vectors.append(vec)
    return vectors


def _embed_single(
    *,
    binary: str,
    model_path: Path,
    threads: int,
    text: str,
) -> list[float]:
    """Runs `llama-embedding` for one input string and immediately exits to free RAM."""
    cmd = [
        binary,
        "-m",
        str(model_path),
        "-t",
        str(threads),
        "--embd-normalize",
        "2",
        "--embd-output-format",
        "json",
        "--no-display-prompt",
        "-p",
        text,
    ]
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
    vectors = _extract_vectors(proc.stdout)
    return vectors[0]


def _embed_batch(texts: list[str]) -> tuple[str, list[list[float]]]:
    model_path = Path(_env_str("EMBEDDER_MODEL_PATH", "/models/Qwen3-Embedding-4B-Q4_K_M.gguf"))
    binary = _env_str("EMBEDDER_BIN", "/app/llama-embedding")
    threads = _env_int("EMBEDDER_THREADS", 4)
    if not model_path.is_file():
        msg = f"Embedding GGUF model not found at {model_path}"
        raise FileNotFoundError(msg)
    with _LOCK:
        vectors = [
            _embed_single(binary=binary, model_path=model_path, threads=threads, text=item)
            for item in texts
        ]
    return model_path.name, vectors


class _EmbedderHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler exposing `/health` and `/v1/embeddings`."""

    def _send_json(self, status: HTTPStatus, payload: dict[str, str | bool | list[dict[str, str | int | list[float]]]]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            model_path = Path(
                _env_str("EMBEDDER_MODEL_PATH", "/models/Qwen3-Embedding-4B-Q4_K_M.gguf")
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model_path": str(model_path),
                    "model_present": model_path.is_file(),
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _parse_texts(self) -> tuple[list[str] | None, str]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > _MAX_BODY_BYTES:
            return None, "invalid content length"
        raw_body = self.rfile.read(content_length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"invalid json: {exc}"
        raw_input = body.get("input") if isinstance(body, dict) else None
        if isinstance(raw_input, str):
            texts = [raw_input.strip()] if raw_input.strip() else []
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            texts = [x.strip() for x in raw_input if x.strip()]
        else:
            return None, "'input' must be string or list[str]"
        if not texts:
            return None, "'input' must not be empty"
        return texts, ""

    def do_POST(self) -> None:
        if self.path != "/v1/embeddings":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        texts, err = self._parse_texts()
        if texts is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
            return
        try:
            model_name, vectors = _embed_batch(texts)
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
    """Starts the zero-idle-RAM HTTP server."""
    host = _env_str("EMBEDDER_HOST", "0.0.0.0")
    port = _env_int("EMBEDDER_PORT", 8090)
    server = ThreadingHTTPServer((host, port), _EmbedderHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
