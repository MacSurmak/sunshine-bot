"""Strict Pydantic v2 configuration loader separating YAML settings from .env secrets.

Responsibility:
    Loads non-secret runtime parameters from `config.yaml` and secret credentials /
    connection parameters strictly from environment variables, validating every field
    fail-fast before any service starts.

Invariants:
    - Secrets (`BOT_TOKEN`, `DB_*`, `REDIS_URL`, `OPENWEATHER_API_KEY`, `LLM_API_KEY`,
      optional `ENCRYPTION_KEY`, `WEBHOOK_SECRET`, `TELEGRAM_API_ID`,
      `TELEGRAM_API_HASH`) MUST come exclusively from environment variables;
      never stored in `config.yaml`.
    - Single uniform DB configuration format (`DB_HOST`, `DB_PORT`, `DB_NAME`,
      `DB_USER`, `DB_PASSWORD`) for both local compose Postgres and external PG 18.
    - Model generation parameters (temperature, top_p) live in OpenWebUI defaults
      and are intentionally omitted from `LlmSettings`.
    - All settings models are frozen (`ConfigDict(frozen=True, extra="forbid")`).

Dependencies:
    pydantic, pyyaml, urllib.parse, zoneinfo, bot_core.domain.enums,
    bot_core.domain.exceptions.

Extension Point:
    Add new nested frozen Pydantic models (e.g. `ImmichSettings`, `CartographySettings`)
    to `Settings` and declare matching sections in `config.example.yaml`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from bot_core.domain.enums import AuthMode
from bot_core.domain.exceptions import StartupValidationError

_DEFAULT_CONFIG_FILENAME: Final[str] = "config.yaml"
_LOCAL_BOT_API_URL: Final[str] = "http://telegram-bot-api:8081"
_MAX_PORT: Final[int] = 65535
_VALID_LOG_LEVELS: Final[frozenset[str]] = frozenset(
    {"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"}
)


class _StrictModel(BaseModel):
    """Base frozen Pydantic model rejecting unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class AppSettings(_StrictModel):
    """Application identity, default timezone, and logging configuration."""

    name: str = Field(min_length=1)
    timezone: str = Field(min_length=1)
    log_level: str
    log_file: str

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            msg = f"Invalid IANA timezone: '{value}'"
            raise ValueError(msg) from exc
        return value

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in _VALID_LOG_LEVELS:
            msg = f"Unsupported log_level: '{value}'"
            raise ValueError(msg)
        return normalized


class TelegramSettings(_StrictModel):
    """Telegram access policy, admin list, localization, and Local Bot API toggle."""

    admin_ids: tuple[int, ...] = Field(min_length=1)
    default_language: str = Field(min_length=2, max_length=10)
    supported_languages: tuple[str, ...] = Field(min_length=1)
    auth_mode: AuthMode
    use_local_api: bool

    @property
    def local_api_url(self) -> str:
        """Returns the internal Local Bot API base URL when `use_local_api` is enabled."""
        return _LOCAL_BOT_API_URL if self.use_local_api else ""

    @field_validator("admin_ids")
    @classmethod
    def _validate_admin_ids(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        for admin_id in value:
            if admin_id <= 0:
                msg = f"Admin Telegram ID must be positive, got {admin_id}"
                raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_default_in_supported(self) -> TelegramSettings:
        if self.default_language not in self.supported_languages:
            msg = (
                f"default_language '{self.default_language}' must be present in "
                f"supported_languages {self.supported_languages}"
            )
            raise ValueError(msg)
        return self


class WeatherSettings(_StrictModel):
    """OpenWeatherMap request timeout settings (saved places live strictly in PostgreSQL)."""

    timeout_sec: int = Field(ge=3, le=60)


class LlmSettings(_StrictModel):
    """OpenWebUI / OpenAI-compatible gateway settings (model params stay in OpenWebUI)."""

    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    timeout_sec: int = Field(ge=10, le=300)
    max_tool_steps: int = Field(ge=2, le=16)
    searxng_url: str = ""


class DigestSlotSettings(_StrictModel):
    """Declarative scheduled digest slot (cron time + required/random modifier sets)."""

    id: str = Field(min_length=1, max_length=16, pattern=r"^[a-z0-9_]+$")
    label: str = Field(min_length=1, max_length=64)
    hour: int = Field(ge=0, le=23)
    minute: int = Field(ge=0, le=59)
    window_end_hour: int | None = Field(default=None, ge=0, le=23)
    window_end_minute: int | None = Field(default=None, ge=0, le=59)
    required: tuple[str, ...] = ()
    random_pool: tuple[str, ...] = ()
    random_min: int = Field(default=0, ge=0, le=20)
    random_max: int = Field(default=0, ge=0, le=20)
    exclude_same_day_from: tuple[str, ...] = ()

    @property
    def has_random_window(self) -> bool:
        """True when this slot schedules at a random minute inside `[start, window_end]`."""
        return self.window_end_hour is not None and self.window_end_minute is not None

    @model_validator(mode="after")
    def _validate_random_bounds(self) -> DigestSlotSettings:
        if self.random_min > self.random_max:
            msg = f"Slot '{self.id}': random_min ({self.random_min}) > random_max ({self.random_max})"
            raise ValueError(msg)
        if (self.window_end_hour is None) != (self.window_end_minute is None):
            msg = f"Slot '{self.id}': set both window_end_hour and window_end_minute, or omit both"
            raise ValueError(msg)
        if self.window_end_hour is not None and self.window_end_minute is not None:
            start_min = self.hour * 60 + self.minute
            end_min = self.window_end_hour * 60 + self.window_end_minute
            if end_min <= start_min:
                msg = f"Slot '{self.id}': window_end must be strictly after start time"
                raise ValueError(msg)
        return self


class DigestSettings(_StrictModel):
    """Declarative digest slots and blind nickname shortlist parameters."""

    slots: tuple[DigestSlotSettings, ...] = Field(min_length=1)
    space_path: str = Field(min_length=1)
    world_cities_path: str = Field(default="data/world_cities.tsv.gz", min_length=1)
    taste_count: int = Field(ge=1, le=50)
    explore_count: int = Field(ge=1, le=50)
    history_context_days: int = Field(ge=1, le=30)

    @model_validator(mode="after")
    def _validate_slots(self) -> DigestSettings:
        ids = [slot.id for slot in self.slots]
        if len(set(ids)) != len(ids):
            msg = "digest.slots contains duplicate slot ids"
            raise ValueError(msg)
        known = frozenset(ids)
        for slot in self.slots:
            for ref in slot.exclude_same_day_from:
                if ref not in known or ref == slot.id:
                    msg = f"Slot '{slot.id}' references invalid exclude_same_day_from='{ref}'"
                    raise ValueError(msg)
        return self

    def get_slot(self, slot_id: str) -> DigestSlotSettings | None:
        """Returns the configured slot matching `slot_id`, or None if absent."""
        for slot in self.slots:
            if slot.id == slot_id:
                return slot
        return None


class ImmichSettings(_StrictModel):
    """Optional Immich shared-album photo memory settings."""

    enabled: bool = False
    base_url: str = ""
    album_id: str = ""
    timeout_sec: int = Field(default=15, ge=3, le=60)

    @model_validator(mode="after")
    def _validate_enabled_fields(self) -> ImmichSettings:
        if self.enabled:
            url = self.base_url.strip()
            if not url.startswith(("http://", "https://")):
                msg = "immich.base_url must start with 'http://' or 'https://' when immich.enabled is true"
                raise ValueError(msg)
            if not self.album_id.strip():
                msg = "immich.album_id must be set when immich.enabled is true"
                raise ValueError(msg)
        return self


class ThrottlingSettings(_StrictModel):
    """Rate-limiting thresholds for callback double-clicks and message flooding."""

    callback_lock_ms: int = Field(ge=100, le=10000)
    message_window_sec: int = Field(ge=1, le=60)
    message_ban_sec: int = Field(ge=1, le=300)
    message_warn_cooldown_sec: int = Field(ge=1, le=300)


class RedisSettings(_StrictModel):
    """TTL policies for internal Redis namespaces."""

    fsm_state_ttl_sec: int = Field(ge=60)
    fsm_data_ttl_sec: int = Field(ge=60)
    last_seen_debounce_sec: int = Field(ge=10)
    error_alert_debounce_sec: int = Field(ge=5)


class DatabaseSettings(_StrictModel):
    """SQLAlchemy async connection pool tuning parameters."""

    pool_size: int = Field(ge=1, le=100)
    max_overflow: int = Field(ge=0, le=100)
    pool_timeout_sec: int = Field(ge=1, le=120)
    pool_recycle_sec: int = Field(ge=30, le=3600)
    echo_sql: bool


class WebhookSettings(_StrictModel):
    """Optional webhook HTTP server parameters (secret token lives in .env)."""

    enabled: bool
    base_url: str
    path: str
    host: str
    port: int = Field(ge=1, le=65535)

    @model_validator(mode="after")
    def _validate_webhook_url(self) -> WebhookSettings:
        if self.enabled and not self.base_url.startswith("https://"):
            msg = "webhook.base_url must start with 'https://' when webhook.enabled is true"
            raise ValueError(msg)
        return self


class HealthSettings(_StrictModel):
    """Internal HTTP healthcheck server settings (/health/live and /health/ready)."""

    enabled: bool
    host: str
    port: int = Field(ge=1, le=65535)


class SchedulerSettings(_StrictModel):
    """APScheduler execution mode configuration."""

    enabled: bool
    standalone_mode: bool


class SecretsSettings(_StrictModel):
    """Strictly environment-sourced secrets and connection strings."""

    bot_token: SecretStr
    db_dsn: SecretStr
    redis_url: SecretStr
    openweather_api_key: SecretStr
    llm_api_key: SecretStr
    encryption_key: SecretStr | None = None
    webhook_secret: SecretStr | None = None
    telegram_api_id: SecretStr | None = None
    telegram_api_hash: SecretStr | None = None
    immich_api_key: SecretStr | None = None


class _YamlRootSettings(_StrictModel):
    """Schema matching the top-level structure of config.yaml."""

    app: AppSettings
    telegram: TelegramSettings
    weather: WeatherSettings
    llm: LlmSettings
    digest: DigestSettings
    immich: ImmichSettings = Field(default_factory=ImmichSettings)
    throttling: ThrottlingSettings
    redis: RedisSettings
    database: DatabaseSettings
    webhook: WebhookSettings
    health: HealthSettings
    scheduler: SchedulerSettings


class Settings(_StrictModel):
    """Unified immutable runtime configuration root."""

    app: AppSettings
    telegram: TelegramSettings
    weather: WeatherSettings
    llm: LlmSettings
    digest: DigestSettings
    immich: ImmichSettings = Field(default_factory=ImmichSettings)
    throttling: ThrottlingSettings
    redis: RedisSettings
    database: DatabaseSettings
    webhook: WebhookSettings
    health: HealthSettings
    scheduler: SchedulerSettings
    secrets: SecretsSettings

    @property
    def tz(self) -> ZoneInfo:
        """Returns the validated ZoneInfo instance for the configured default timezone."""
        return ZoneInfo(self.app.timezone)


def _require_env(env: Mapping[str, str], key: str) -> str:
    """Extracts a mandatory non-empty environment variable or fails fast."""
    if key not in env:
        msg = f"Missing required environment variable: '{key}'"
        raise StartupValidationError(msg)
    value = env[key].strip()
    if not value:
        msg = f"Environment variable '{key}' must not be empty"
        raise StartupValidationError(msg)
    return value


def _optional_env(env: Mapping[str, str], key: str) -> SecretStr | None:
    """Extracts an optional SecretStr environment variable (returns None if unset or blank)."""
    if key not in env:
        return None
    value = env[key].strip()
    return SecretStr(value) if value else None


def resolve_db_dsn(env: Mapping[str, str]) -> str:
    """Builds the canonical asyncpg DSN from the 5 uniform `DB_*` environment variables.

    Raises:
        StartupValidationError: If any of `DB_HOST`, `DB_PORT`, `DB_NAME`,
            `DB_USER`, or `DB_PASSWORD` is missing, blank, or has an invalid port.
    """
    host = _require_env(env, "DB_HOST")
    port_raw = _require_env(env, "DB_PORT")
    try:
        port = int(port_raw)
    except ValueError as exc:
        msg = f"Environment variable 'DB_PORT' must be an integer, got '{port_raw}'"
        raise StartupValidationError(msg) from exc
    if not (1 <= port <= _MAX_PORT):
        msg = f"Environment variable 'DB_PORT' must be between 1 and {_MAX_PORT}, got {port}"
        raise StartupValidationError(msg)

    name = _require_env(env, "DB_NAME")
    user = _require_env(env, "DB_USER")
    password = _require_env(env, "DB_PASSWORD")
    return (
        f"postgresql+asyncpg://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{quote_plus(name)}"
    )


def load_settings(
    *,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    db_dsn_override: str | None = None,
) -> Settings:
    """Loads and validates config.yaml and required environment secrets.

    Args:
        config_path: Explicit path to YAML file. When None, reads CONFIG_PATH env
            variable if present, otherwise defaults to `./config.yaml`.
        env: Optional environment mapping for deterministic testing; defaults to os.environ.
        db_dsn_override: Optional explicit DSN override for offline SQLite test fixtures.

    Returns:
        Validated immutable Settings instance.

    Raises:
        StartupValidationError: If YAML is missing/malformed or required env vars fail validation.
    """
    source_env: Mapping[str, str] = os.environ if env is None else env
    if config_path is not None:
        resolved_path = config_path
    elif "CONFIG_PATH" in source_env and source_env["CONFIG_PATH"].strip():
        resolved_path = Path(source_env["CONFIG_PATH"].strip())
    else:
        resolved_path = Path(_DEFAULT_CONFIG_FILENAME)

    if not resolved_path.is_file():
        msg = f"Configuration YAML file not found: '{resolved_path}'"
        raise StartupValidationError(msg)

    raw_yaml = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw_yaml, dict):
        msg = f"Configuration file '{resolved_path}' must contain a YAML mapping"
        raise StartupValidationError(msg)

    try:
        yaml_cfg = _YamlRootSettings.model_validate(raw_yaml)
        db_dsn = db_dsn_override if db_dsn_override is not None else resolve_db_dsn(source_env)
        tg_api_id = _optional_env(source_env, "TELEGRAM_API_ID")
        tg_api_hash = _optional_env(source_env, "TELEGRAM_API_HASH")
        immich_api_key = _optional_env(source_env, "IMMICH_API_KEY")
        if yaml_cfg.telegram.use_local_api and (tg_api_id is None or tg_api_hash is None):
            msg = (
                "telegram.use_local_api is true, so TELEGRAM_API_ID and "
                "TELEGRAM_API_HASH must be set in .env"
            )
            raise StartupValidationError(msg)
        if yaml_cfg.immich.enabled and immich_api_key is None:
            msg = "immich.enabled is true, so IMMICH_API_KEY must be set in .env"
            raise StartupValidationError(msg)

        secrets = SecretsSettings(
            bot_token=SecretStr(_require_env(source_env, "BOT_TOKEN")),
            db_dsn=SecretStr(db_dsn),
            redis_url=SecretStr(_require_env(source_env, "REDIS_URL")),
            openweather_api_key=SecretStr(_require_env(source_env, "OPENWEATHER_API_KEY")),
            llm_api_key=SecretStr(_require_env(source_env, "LLM_API_KEY")),
            encryption_key=_optional_env(source_env, "ENCRYPTION_KEY"),
            webhook_secret=_optional_env(source_env, "WEBHOOK_SECRET"),
            telegram_api_id=tg_api_id,
            telegram_api_hash=tg_api_hash,
            immich_api_key=immich_api_key,
        )
    except ValidationError as exc:
        msg = f"Configuration validation failed: {exc}"
        raise StartupValidationError(msg) from exc

    return Settings(
        app=yaml_cfg.app,
        telegram=yaml_cfg.telegram,
        weather=yaml_cfg.weather,
        llm=yaml_cfg.llm,
        digest=yaml_cfg.digest,
        immich=yaml_cfg.immich,
        throttling=yaml_cfg.throttling,
        redis=yaml_cfg.redis,
        database=yaml_cfg.database,
        webhook=yaml_cfg.webhook,
        health=yaml_cfg.health,
        scheduler=yaml_cfg.scheduler,
        secrets=secrets,
    )
