---
name: sunshine-bot-architect
description: Self-contained architectural contract, DI wiring reference, strict Python 3.14 typing/linting rules, and domain invariants for `sunshine-bot` (aiogram 3.34+, Bot API 10+ Rich Messages, SQLAlchemy 2.x async, Redis 8, Alembic, Kahn DAG, on-demand llama-embedding sidecar). Read BEFORE designing, generating, or modifying any module in this repository.
---

# `sunshine-bot` Engineering Skill & Architectural Contract

## 1. Dependency Graph & Runtime Pipeline

Enforce this strict acyclic import order:
`domain` -> `config` -> `lexicon` -> `infrastructure` -> `application` -> `presentation` -> `main`

### Outer Middleware Order (Registered in `main.py`)
1. `DbSessionMiddleware` -> injects `data["session"]: AsyncSession` (1 session per update).
2. `UserContextMiddleware` -> loads/provisions `data["user"]: User`, sets `data["lang"]: str` and `data["responder"]: Responder`, debounces `last_seen_at` in Redis.
3. `AuthMiddleware` -> enforces `user.is_banned` across ALL modes (`open`, `whitelist`, `invite_only`), then `auth_mode`, bypassing admins automatically.
4. `ThrottlingMiddleware` -> atomic Redis double-click lock (`cb_lock:{uid}`) + 3-step message flood escalation (`flood:{uid}`).

### Core Dispatcher DI Keys (`main.py`)
- `settings: Settings`, `redis_client: Redis`, `lexicon: LexiconRegistry`, `screen_manager: ScreenManager`, `chat_coordinator: ChatCoordinator`, `broadcast_service: BroadcastService`, `http_client: httpx.AsyncClient`, `vault: FernetVault | None`
- Domain services: `digest_service: DigestService`, `note_service: NoteService`, `chat_agent: ChatAgentService`, `daily_plan_store: DailyPlanStore`, `pinned_nickname_store: PinnedNicknameStore`, `nickname_space_store: NicknameSpaceStore`, `word_embed_worker: WordEmbedWorker`, `weather_client: OpenWeatherClient`, `geocoder_client: ReverseGeocoderClient`
- Per-update keys from middlewares: `session: AsyncSession`, `user: User`, `lang: str`, `responder: Responder`

## 2. Architectural Invariants & Hard Bans

- **Maximum Unification**: one domain entity = one model, one table/store, one pipeline, one code path. Never introduce parallel tables, parallel modifiers, or special-case branches for the same domain concept (e.g., all words/nicknames live in unified `word_ratings` + `nicknames_space.npz` via a single `NicknameModifier`).
- **Zero Non-`/start` Slash Commands**: `/start` (`CommandStart`) is the ONLY slash command in the entire bot. All other actions use natural language (`ChatAgentService`) or inline keyboards.
- **Pure Domain-Agnostic Prompts (`prompts/*.md`)**: never put concrete examples, anti-examples, or one-off patches into prompt files, and never hardcode prompts in Python. Modifier-specific instructions belong strictly inside each modifier's `ComposerBrief`.
- **Non-Deleting UI (`ScreenManager`)**: never call `bot.delete_message()` or `message.answer()` for interactive screens. Always use `responder.show_screen(...)`, `responder.send_card(...)`, `responder.edit_message(...)`, `responder.edit_reply_markup(...)`, `screen_manager.push_screen(...)`, `screen_manager.send_notice(...)`, or `screen_manager.send_rich_notice(...)`. Never call `edit_message_text` over an `InputRichMessage` (use `edit_reply_markup` to preserve photos, maps, dividers, and spoilers).
- **Router-Level RBAC (`IsAdminFilter`)**: protect admin routers (`admin.router`, `sunshine.admin_router`) with `IsAdminFilter()` on `router.message` and `router.callback_query` instead of repeating `if not user.is_admin:` inside handlers.
- **Redis vs PostgreSQL Boundary**: durable domain data (`users`, `saved_places`, `context_notes`, `daily_digests`, `word_ratings`, `shortlist_logs`, `digest_deliveries`) lives in PostgreSQL (`migrations/versions/0001..0007`); ephemeral/TTL state (`ui:screen:*`, `fsm:*`, `daily_plan:*`, `pinned_nickname:*`, `chat_history:*`, throttle locks) lives in internal Redis 8.
- **SSOT Helpers**: reuse `domain/pagination.py` (`PageSlice`, `compute_page_bounds`, `paginate_sequence`), `domain/formatting.py` (`JsonValue`, `markdown_to_telegram_html`), `presentation/messaging/typing.py` (`typing_indicator`), and `application/note_service.py` (`create_structured_note`).
- **Zero Legacy & Zero Backward Compatibility**: delete superseded tables, flags, and code paths cleanly rather than carrying compatibility shims.

## 3. Strict Python 3.14 Typing, Linting & Error Rules

All code in `src/`, `tests/`, `migrations/`, `embedder/`, and `scripts/` must pass `devtool check`, `ruff check`, `mypy src tests`, and `pyright` (`"typeCheckingMode": "strict"` with only `reportMissingTypeStubs` and `reportUnknownMemberType` disabled for untyped third-party stubs):

1. **Full Static Typing**: annotate all parameters, return types (including `-> None`), module constants (`Final[...]`), and `__all__: Final[tuple[str, ...]]`. Never use `Any`, `object`, `nonlocal`, or `global`. Type all JSON boundaries with `JsonValue` and narrow via `isinstance`.
2. **Async Context Managers**: annotate `@asynccontextmanager` functions with `-> AsyncGenerator[T]` (never `AsyncIterator[T]`).
3. **Ruff & Devtool Laws**: no lazy imports (`PLC0415`), no blocking I/O inside `async def`, no magic numbers in comparisons (`PLR2004`), no cross-module private member access (`SLF`), no `# noqa` / `# type: ignore` / `pass` / `...` / `TODO`, no positional defaults on multi-arg functions where keyword-only applies, no silent `or ""` / `or []` fallbacks hiding `None`, and English-only comments/docstrings/commits (`RUF003`).
4. **Fail-Fast Validation**: validate config, env vars, YAML lexicons (`TypeAdapter(dict[str, str])`), and external JSON responses strictly; never swallow exceptions silently.

## 4. Mandatory Verification Gate (Before Every Commit / Push)

1. `devtool check` -> **0 violations** across all Python files (Ruff + AST + Cross-File + Pyright strict).
2. `ruff check src tests migrations embedder scripts` -> **0 errors**.
3. `mypy src tests` -> **0 errors**.
4. `pytest --cov=bot_core --cov-report=term-missing` -> **100% pass** (real invariants, `@pytest.mark.parametrize` boundaries, negative fail-fast tests, isolated SQLite + `fakeredis` + `MockBot`).
5. Production deployment on `CT 124` (`/opt/sunshine-bot`) uses `make up-local` (never `make test-docker`), followed by verifying `http://127.0.0.1:8081/health/ready` and `embedder:8090/health`.
