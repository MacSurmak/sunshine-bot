---
name: tg-bot-template-architect
description: Self-contained architectural contract, DI wiring reference, strict Python 3.14 typing/linting rules, and feature extension runbook for Telegram bots built on `tg-bot-template` (aiogram 3.x, SQLAlchemy 2.x async, Redis 8, Alembic). Read BEFORE designing, generating, or modifying any module in this repository or any project forked from it.
---

# `tg-bot-template` Engineering Skill & Architectural Contract

## 1. Dependency Graph & Runtime Pipeline

Enforce this strict acyclic import order:
`domain` -> `config` -> `lexicon` -> `infrastructure` -> `application` -> `presentation` -> `main`

### Outer Middleware Order (Registered in `main.py`)
1. `DbSessionMiddleware` -> injects `data["session"]: AsyncSession` (1 session per update).
2. `UserContextMiddleware` -> loads/provisions `data["user"]: User` (1 query), sets `data["lang"]: str` and `data["responder"]: Responder`, debounces `last_seen_at` in Redis, logs `User <id> (@<username>) -> <action> (<ms>)`.
3. `AuthMiddleware` -> enforces `user.is_banned` across ALL modes (`open`, `whitelist`, `invite_only`), then `auth_mode`, bypassing admins automatically.
4. `ThrottlingMiddleware` -> atomic Redis double-click lock (`cb_lock:{uid}`) + 3-step message flood escalation (`flood:{uid}`).

### Built-in Dispatcher DI Keys (`main.py`)
Handlers and middlewares receive these directly as keyword arguments:
- `settings: Settings` (validated YAML + `.env`)
- `redis_client: Redis` (internal AOF-backed sidecar, no exposed host port)
- `lexicon: LexiconRegistry`
- `screen_manager: ScreenManager`
- `broadcast_service: BroadcastService` (`run()` for HTML text, `run_copy()` for any Telegram media/message)
- `http_client: httpx.AsyncClient` (shared managed async client; closed on shutdown)
- `vault: FernetVault | None` (active only when `ENCRYPTION_KEY` is set in `.env`)

And from `UserContextMiddleware` per update:
- `session: AsyncSession`, `user: User`, `lang: str`, `responder: Responder`

---

## 2. Hard Bans (Never Generate These Anti-Patterns)

| Forbidden Anti-Pattern | Required Template Pattern |
| :--- | :--- |
| Calling `message.answer()`, `bot.send_message()`, or `bot.delete_message()` for interactive UI screens | Always use `await responder.show_screen(text, reply_markup=..., photo=..., document=...)` (or `screen_manager.push_screen(...)` in cron jobs). Use `responder.send_to(...)` ONLY for non-interactive alerts without buttons. |
| Opening a 2nd `AsyncSession` in middlewares/filters or writing a global `storage.py` dict | Reuse injected `session: AsyncSession` via a dedicated repository in `infrastructure/db/repos/`. |
| Calling `Base.metadata.create_all()` at startup | Define models in `domain/<feature>.py`, import in `migrations/env.py`, create Alembic revisions. |
| Storing `active_screen_msg_id` in PostgreSQL | Keep ephemeral UI state in internal Redis (`RedisKeys` in `infrastructure/redis/client.py`). |
| Hardcoding UI strings or formatting messages with raw `f"..."` in handlers | Add fields to `src/bot_core/lexicon/schema.py` and translations in BOTH `locales/ru/*.yaml` and `locales/en/*.yaml`. |
| Using `AwareDateTime` or naive `datetime.now()` | Store all DB timestamps in UTC (`DateTime(timezone=True)` via `TimestampMixin`); format for display with `format_user_dt(dt, user_timezone=user.timezone)`. |
| Putting secrets (`BOT_TOKEN`, `DB_PASSWORD`, API keys) in `config.yaml` or duplicating passwords in `.env` | Keep secrets in `.env` (`SecretStr` in `Settings`) and use the uniform 5-field PG contract (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`). |
| Lazy imports inside functions, blocking I/O in `async def`, or writing `.env` at runtime | Top-level imports only, async-only I/O (`http_client`, `aiofiles`), fail fast via `StartupValidationError`. |

---

## 3. Strict Python 3.14 Typing, Linting & Error Rules

All code in `src/`, `migrations/`, and `tests/` must satisfy `ruff` (configured in `pyproject.toml`), `mypy --strict`, and `pyright` (`pyrightconfig.json`):

1. **Zero Untyped or Weakly Typed Constructs:**
   - Every function and method must have full parameter and return type annotations (including `-> None`).
   - Annotate all module-level constants, routers, and configuration objects with `Final[...]` (e.g., `router: Final[Router] = Router(name="...")`).
   - Never use `Any`, `object`, `nonlocal`, or `global`. Use concrete types, `TypedDict`, PEP 695 `type Alias = ...`, or `Protocol`.
   - Use `types.MappingProxyType` for immutable module-level dictionaries instead of mutable `dict` globals.
2. **Ruff Enforcement (`pyproject.toml`):**
   - **No lazy imports (`PLC0415`):** all `import` statements belong at module top level.
   - **No blocking I/O in async (`ASYNC`):** never call `open()`, `time.sleep()`, `requests`, or sync `subprocess` inside `async def`.
   - **No magic numbers in comparisons (`PLR2004`):** extract numeric thresholds/status codes into named `Final[int]` constants.
   - **No private member access across modules (`SLF`):** expose clean public methods/properties instead of reading `_private` attributes.
   - **No suppression comments or stubs:** never write `# noqa`, `# type: ignore`, `pass`, `...`, or `TODO` placeholders.
   - **Comments & docstrings in English (`RUF003`):** every module starts with a Responsibility / Invariants / Dependencies / Extension Point docstring; every public class/function has a Google-style docstring.
3. **Fail-Fast & Error Handling:**
   - Never swallow exceptions silently or return fake fallback values on corrupted state or invalid config.
   - Only catch narrow, expected exceptions (e.g., `TelegramRetryAfter`, `TelegramForbiddenError`, `ZoneInfoNotFoundError`) with explicit recovery or logging; let unexpected handler errors propagate to `@router.errors()`.

---

## 4. Concrete Extension Recipes

### Recipe A: Bootstrap a New Bot from `tg-bot-template`
1. Create repo via GitHub **Use this template** -> clone locally.
2. Copy `.env.example` -> `.env` and `config.example.yaml` -> `config.yaml`.
3. Run `make gen-secrets` and fill `BOT_TOKEN` + `DB_PASSWORD` (plus `ENCRYPTION_KEY` / `WEBHOOK_SECRET` / `TELEGRAM_API_ID`+`HASH` if enabled).
4. Keep `DB_HOST=postgres` for `make up-local`, or set `DB_HOST=<pg-host>` + tenant creds for `make up-ext`.
5. Run `make test-docker` before writing feature code to confirm baseline green state.

### Recipe B: Add a New Database Entity + Repository
1. Create `src/bot_core/domain/<feature>.py` inheriting `(TimestampMixin, Base)` with SQLAlchemy 2.x `Mapped[...]` / `mapped_column(...)` and `DateTime(timezone=True)` for timestamps.
2. Import the new model in `migrations/env.py` so Alembic autogenerate detects it.
3. Generate migration inside Docker or dev env: `alembic revision --autogenerate -m "add_<feature>"` and inspect the generated script.
4. Create `src/bot_core/infrastructure/db/repos/<feature>_repo.py` accepting `session: AsyncSession` in `__init__`; use typed `select()`/`update()` statements only.

### Recipe C: Add an External Async API / LLM Client
1. Create `src/bot_core/infrastructure/clients/<service>.py`.
2. Accept `http_client: httpx.AsyncClient` (and `SecretStr` API key / base URL from `Settings`) in `__init__` — never instantiate a throwaway `httpx.AsyncClient()` per request.
3. Validate external JSON payloads with frozen Pydantic v2 models (`ConfigDict(extra="ignore")`) and raise explicit domain errors on non-2xx responses.
4. Instantiate the client once in `main.py` and pass it via `dp["<service>_client"] = client`.

### Recipe D: Add an Interactive Feature Screen & Router
1. **Lexicon:** Add a frozen `_LexiconSection` subclass in `src/bot_core/lexicon/schema.py`, attach it to `LexiconSchema`, and add matching keys + `{placeholders}` to `locales/ru/<feature>.yaml` and `locales/en/<feature>.yaml`.
2. **Callbacks & FSM:** Add a `CallbackData` subclass in `src/bot_core/presentation/callbacks.py` (2–4 char prefix, total packed payload <64 bytes) and any `StatesGroup` in `states.py`.
3. **Keyboards:** Build `InlineKeyboardMarkup` in `src/bot_core/presentation/keyboards/<feature>_kb.py` using `l10n.<feature>.*` and `build_pagination_row()` for lists.
4. **Handlers:** Create `src/bot_core/presentation/handlers/<feature>.py` with `router: Final[Router] = Router(name="<feature>")`. Render every screen via `await responder.show_screen(...)` (pass `photo=` or `document=` for media; captions >1024 chars overflow cleanly).
5. **Wiring:** Pass `feature_router` to `build_root_router(extra_routers=[feature_router])` in `main.py` — `handlers/__init__.py` guarantees it mounts **before** `fallback_router`.

### Recipe E: Add a Scheduled / Morning Push Job
1. Put business logic in `src/bot_core/application/<feature>.py`.
2. Register the async job in `main.py` (and `scheduler_entry.py` if `scheduler.standalone_mode: true`) via:
   `scheduler_manager.add_cron_job(job_fn, job_id="<id>", hour="08", minute="30")`
3. Inside the job:
   - Use `await screen_manager.push_screen(chat_id=..., text=..., reply_markup=..., photo=...)` when the push has interactive buttons (retires yesterday's screen and becomes the active bottom screen).
   - Use `await screen_manager.send_notice(chat_id=..., text=...)` when sending a plain text notification without buttons.

---

## 5. Mandatory Verification Gate (Before Every Commit / Push)

1. Run `make test-docker` (executes inside a clean `python:3.14-slim` container with zero host `.venv` pollution):
   - `ruff check src tests migrations` -> **0 errors**
   - `mypy src` (`strict = true`) -> **0 errors**
   - `pytest -v --cov=bot_core --cov-report=term-missing` -> **100% pass** (tests must cover real edge cases using isolated in-memory SQLite + `fakeredis` + `MockBot`, including lexicon parity, >48h fallback, concurrency locks, and error paths — never trivial `assert 1 + 1 == 2` stubs).
2. If `pyright` is installed in the active environment, verify `pyright src/ migrations/ tests/` -> **0 errors**.
3. Confirm `locales/ru/*.yaml` and `locales/en/*.yaml` have identical keys and `{placeholders}`, and `migrations/versions/` has no unapplied model drift.
