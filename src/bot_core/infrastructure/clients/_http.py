"""Shared HTTP transient retry helper for outbound infrastructure clients.

Responsibility:
    Centralizes retry-with-backoff on transient `httpx.TimeoutException` and
    `httpx.ConnectError` failures so weather, climate archive, and other HTTP
    clients never duplicate retry loops.

Invariants:
    - Re-raises the final `httpx.TimeoutException` or `httpx.ConnectError` once
      `max_attempts` is exhausted; never swallows unexpected exceptions.
    - Never instantiates its own `httpx.AsyncClient`; callers pass the shared client.

Dependencies:
    asyncio, collections.abc, httpx, loguru.

Extension Point:
    Add shared retryable-status or POST retry helpers here as new external API
    clients are introduced.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import httpx
from loguru import logger


async def get_with_transient_retry(
    http: httpx.AsyncClient,
    url: str,
    *,
    params: Mapping[str, str | int | float],
    timeout_sec: float,
    max_attempts: int,
    base_delay_sec: float,
    service_label: str,
    headers: Mapping[str, str] | None = None,
    linear_backoff: bool = True,
) -> httpx.Response:
    """Executes an `httpx.AsyncClient.get` call with retry on transient timeout/connect errors."""
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return await http.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout_sec,
            )
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            if attempt >= attempts:
                raise
            logger.warning(
                "{} transient {} (attempt {}/{}), retrying: {}",
                service_label,
                type(exc).__name__,
                attempt,
                attempts,
                exc,
            )
            delay = base_delay_sec * attempt if linear_backoff else base_delay_sec
            await asyncio.sleep(delay)
    msg = f"Unreachable retry loop exit for {service_label}"
    raise RuntimeError(msg)
