"""HTTP healthcheck server exports (/health/live and /health/ready).

Responsibility:
    Exposes `HealthServer` for Docker and Kubernetes liveness/readiness probes.

Invariants:
    - Readiness probe actively verifies Telegram API, PostgreSQL, and Redis.

Dependencies:
    bot_core.infrastructure.health.server.

Extension Point:
    Add extra dependency checks inside `HealthServer._handle_ready`.
"""

from typing import Final

from bot_core.infrastructure.health.server import HealthServer

__all__: Final[tuple[str, ...]] = ("HealthServer",)
