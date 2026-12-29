# sunshine-bot

Production-ready, strictly typed **Python 3.14 + aiogram 3.34+** Telegram bot delivering modular daily Rich Message digests (Telegram Bot API 10+), natural-language LLM chat tools, semantic Russian nickname sampling, and local weather/memory/science subagents. Built on `tg-bot-template`.

## Architecture Overview

- **Unified Modifier DAG (`src/bot_core/application/pipeline/`)**: generic `ArtifactBus` with covariant typed `ArtifactKey[T]` channels (`GEO_TARGETS`, `MEDIA_ASSETS`, `WEATHER_REPORTS`, `NICKNAME_SELECTIONS`, `COMPOSER_BRIEFS`, `RICH_SECTIONS`, `HISTORY_TAGS`) and a 2-layer Kahn DAG (`resolve_dag_layers`, `run_modifier_dag`).
- **Slotless Daily Planner (`daily_planner.py`)**: declarative `digest:` window (`09:00-22:00`, `daily_count`, `min_gap_minutes`, per-modifier `placement` / `weight` / `max_per_day` / `slot_cost`), persisted in Redis (`48h` TTL) and scheduled via `APScheduler`.
- **Unified `word_ratings` + Semantic Nickname Space (`word_ratings.py`, `sampler.py`)**: single PostgreSQL table `word_ratings` (5-point scale `1..5`) + OpenCorpora `.npz` vector space (`data/nicknames_space.npz`) + `PinnedNicknameStore` in Redis. Manual words are embedded into `.npz` and rated `5`; morning digests explore via CSLS/LogSumExp, subsequent digests reuse today's `4..5` word or draw weighted `5 > 4` favorites.
- **Zero-Idle-RAM On-Demand Embedder (`embedder/server.py`)**: pure-stdlib HTTP sidecar (`~18 MB` idle RAM) exposing `/health` and `/v1/embeddings` by spawning a single batched `llama-embedding` subprocess (`--pooling last --embd-normalize 2 --embd-separator <#sep#>`) under a mutex and reclaiming 100% of model RAM on exit.
- **Isolated Thematic Subagents (`subagent.py`, `subagent_tools.py`, `thematic_modifiers.py`)**: serialized `SubagentRunner` with Pydantic v2 `submit_result` self-correction loops for `nickname`, `world_city` (spherical H3 `res=2` 1,974-hex 3-level `pick_least_used` + SearXNG), `immich_memory` (Immich + 64-bit `dHash` + Haversine route + ERA5 weather + vision captions), `earth_news` (OpenAlex + strict DOI verification), and `this_day_in_history` (SearXNG).
- **Zero-Slash-Commands UX + `ChatAgentService`**: `/start` is the sole slash command; all user and admin interactions run via natural language (`ChatAgentService` with role-isolated tools) or inline keyboards.
- **Non-Deleting UI & Coordination (`ScreenManager`, `ChatCoordinator`)**: `ActiveScreen` (`<msg_id>:e` / `<msg_id>:p`) retires stale inline buttons without ever calling `delete_message`; reactions update only `reply_markup` (`edit_reply_markup`) so Bot API 10+ Rich Messages stay intact; `ChatCoordinator` handles per-chat burst debounce, navigation epochs, and non-reentrant `heavy_guard`.
- **Router-Level RBAC (`IsAdminFilter`)**: mounted once on `admin.router` and `sunshine.admin_router` (zero manual `if not user.is_admin:` boilerplate).

## Quick Start

1. Generate strong credentials: `make gen-secrets`.
2. Copy `.env.example` to `.env` and `config.example.yaml` to `config.yaml`.
3. Fill in `BOT_TOKEN`, `DB_PASSWORD`, API keys (`OPENWEATHER_API_KEY`, `OPENWEBUI_API_KEY`, `IMMICH_API_KEY`), and `telegram.admin_ids`.
4. Place `data/nicknames_space.npz` and the GGUF embedding model (`data/models/Qwen3-Embedding-4B-Q4_K_M.gguf`).
5. Deploy with bundled PostgreSQL 18, Redis 8, and `embedder` sidecar: `make up-local` (or `make up-ext` for external PostgreSQL 18).
6. Verify health endpoints: `http://127.0.0.1:8081/health/ready` and `embedder:8090/health`.

## Quality Gates

Run all four verification gates before committing or pushing:

- `devtool check` (Ruff + AST + Cross-File + Pyright strict)
- `ruff check src tests migrations embedder scripts`
- `mypy src tests`
- `pytest --cov=bot_core --cov-report=term-missing`
