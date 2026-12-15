# tg-bot-template

Production-ready, strictly typed **Python 3.14 + aiogram 3.x** Telegram bot template designed to host any business logic cleanly without rewriting infrastructure.

## Core Guarantees
- **Single-Active-Screen UI (`ScreenManager`)**: strictly one interactive message with buttons per chat, always at the bottom of the screen, surviving bot restarts via AOF-backed Redis (`ui:screen:{chat_id}`), with per-chat locking and `>48h` `edit_reply_markup(None)` fallback.
- **Strict Configuration Split**: `.env` for secrets and connection params only (uniform `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`), `config.yaml` for non-secret settings, validated fail-fast via Pydantic v2 at startup.
- **Database Flexibility**: `SQLAlchemy 2.1+ async` + `Alembic` + pure UTC timestamps everywhere (`users.timezone` + `format_user_dt()`). Switch between local compose PostgreSQL 18 (`make up-local`, `DB_HOST=postgres`) and external homelab PostgreSQL 18 (`make up-ext`, `DB_HOST=192.168.10.104`) without changing `.env` structure.
- **Internal Redis 8**: private sidecar (AOF enabled, zero exposed ports), single `redis.asyncio.Redis` client with prefixed key namespaces (`fsm:`, `ui:screen:`, `flood:`, `cb_lock:`, `last_seen:`, `err_alert:`), and finite FSM TTLs.
- **Optional Local Bot API (2 GB Files)**: toggle `telegram.use_local_api: true` to lift Telegram's 50 MB upload / 20 MB download caps to 2000 MB natively on `aiogram` without Telethon/user sessions.
- **Modular Validated Locales**: `locales/{ru,en}/{common,admin,errors}.yaml` validated at startup for 100% key and `{placeholder}` parity.
- **Resilience & Observability**: global `dp.errors` with debounced admin alerts, `my_chat_member` block tracking, HTML-safe 4096-char splitter, `TelegramRetryAfter` handling, optional `FernetVault`, managed `httpx.AsyncClient`, `/health/live` & `/health/ready`, `APScheduler`, GitHub Actions CI, and `devtool` / `ruff` / `mypy --strict` / `pytest --cov`.

## Quick Start
1. Generate strong credentials: `make gen-secrets`.
2. Copy `.env.example` -> `.env` and `config.example.yaml` -> `config.yaml`.
3. Fill in `BOT_TOKEN`, `DB_PASSWORD` (and `DB_HOST` if using external PG 18) in `.env`, plus `telegram.admin_ids` in `config.yaml`.
4. Start the stack:
   - Local bundled Postgres 18: `make up-local`
   - External homelab Postgres 18: `make up-ext`
5. Verify quality & coverage: `make check && make cov`.

## Enabling Local Telegram Bot API (2 GB Files)
1. Obtain `api_id` and `api_hash` once at [https://my.telegram.org/apps](https://my.telegram.org/apps).
2. Fill in `TELEGRAM_API_ID` and `TELEGRAM_API_HASH` in `.env`.
3. Set `telegram.use_local_api: true` in `config.yaml`.
4. Start with `make up-local-api` (the internal URL `http://telegram-bot-api:8081` is wired automatically).

## Extending with Business Logic
1. Add domain models in `src/bot_core/domain/` and import them in `migrations/env.py`, then run `alembic revision --autogenerate -m "..."`.
2. Add repositories in `src/bot_core/infrastructure/db/repos/` and external API clients in `src/bot_core/infrastructure/`.
3. Add localized strings in `locales/{ru,en}/` and extend `LexiconSchema` in `src/bot_core/lexicon/schema.py`.
4. Register new routers in `src/bot_core/presentation/handlers/__init__.py` (always before `fallback_router`) and scheduled jobs in `src/bot_core/infrastructure/scheduler/runner.py`.
