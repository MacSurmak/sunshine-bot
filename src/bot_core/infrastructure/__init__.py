"""Infrastructure layer root package.

Responsibility:
    Groups external I/O adapters: PostgreSQL/SQLite via SQLAlchemy, internal Redis,
    APScheduler runner, and aiohttp healthcheck server.

Invariants:
    - Adapters depend on domain/config, never on presentation handlers.

Dependencies:
    Subpackages db, redis, scheduler, health.

Extension Point:
    Add external API clients (e.g. weather_client, llm_client) as sibling subpackages.
"""
