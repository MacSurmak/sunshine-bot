# syntax=docker/dockerfile:1.7

FROM python:3.14-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python -r pyproject.toml

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --no-deps .

FROM python:3.14-slim AS runtime
WORKDIR /app

# Non-root application user (UID 10001 avoids SYS_UID_MAX warning without --system)
RUN groupadd --gid 10001 botgroup && \
    useradd --uid 10001 --gid botgroup --create-home --shell /usr/sbin/nologin botuser

COPY --from=builder /app/.venv /app/.venv
COPY --chown=botuser:botgroup src ./src
COPY --chown=botuser:botgroup locales ./locales
COPY --chown=botuser:botgroup prompts ./prompts
COPY --chown=botuser:botgroup migrations ./migrations
COPY --chown=botuser:botgroup alembic.ini ./alembic.ini

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER botuser
STOPSIGNAL SIGTERM

# exec replaces shell so Python runs as PID 1 and receives SIGTERM directly
CMD ["sh", "-c", "alembic upgrade head && exec python -m bot_core.main"]
