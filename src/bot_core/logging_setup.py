"""Centralized structured logging configuration using Loguru and stdlib interception.

Responsibility:
    Routes all standard library logging records (aiogram, sqlalchemy, aiohttp,
    apscheduler) into Loguru with accurate caller module/line resolution, optional
    rotating file output, and suppression of noisy transport loggers.

Invariants:
    - Must be called explicitly once from the application entrypoint (never on import).
    - Never swallows exceptions or drops tracebacks from intercepted stdlib records.

Dependencies:
    loguru, standard library logging/sys/pathlib/types.

Extension Point:
    Pass additional noisy third-party logger names via the `muted_loggers` parameter
    when integrating external SDKs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import FrameType
from typing import Final

from loguru import logger

_LOG_ROTATION_SIZE: Final[str] = "20 MB"
_LOG_RETENTION_COUNT: Final[int] = 5
_DEFAULT_MUTED_LOGGERS: Final[tuple[str, ...]] = (
    "aiogram.event",
    "aiogram.middlewares",
    "aiogram.utils.callback_answer",
    "aiohttp.access",
)
_STDLIB_LEVEL_NAMES: Final[tuple[tuple[int, str], ...]] = (
    (logging.DEBUG, "DEBUG"),
    (logging.INFO, "INFO"),
    (logging.WARNING, "WARNING"),
    (logging.ERROR, "ERROR"),
    (logging.CRITICAL, "CRITICAL"),
)


def _resolve_level(levelno: int) -> str | int:
    """Maps a stdlib numeric log level to its Loguru level name."""
    for std_level, name in _STDLIB_LEVEL_NAMES:
        if std_level == levelno:
            return name
    return levelno


class InterceptHandler(logging.Handler):
    """Bridges standard library logging records into Loguru with accurate caller depth."""

    def emit(self, record: logging.LogRecord) -> None:
        """Forwards a stdlib LogRecord to Loguru skipping logging internals on the stack."""
        level: str | int = _resolve_level(record.levelno)
        frame: FrameType | None = logging.currentframe()
        depth = 0
        while frame is not None:
            filename = frame.f_code.co_filename
            is_logging = filename == logging.__file__
            is_frozen = "importlib" in filename and "_bootstrap" in filename
            if depth > 0 and not (is_logging or is_frozen or filename == __file__):
                break
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level,
            record.getMessage(),
        )


def configure_logging(
    level: str,
    *,
    log_file: str = "",
    muted_loggers: tuple[str, ...] = _DEFAULT_MUTED_LOGGERS,
) -> None:
    """Initializes Loguru console/file sinks and intercepts stdlib logging.

    Args:
        level: Minimum log level name (e.g. "INFO", "DEBUG", "WARNING").
        log_file: Optional path to a rotating log file; empty string disables file sink.
        muted_loggers: Stdlib logger names raised to WARNING to suppress noise.
    """
    logger.remove()
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )
    logger.add(sys.stderr, level=level, format=log_format, enqueue=True)

    if log_file:
        target = Path(log_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            target,
            level=level,
            format=log_format,
            rotation=_LOG_ROTATION_SIZE,
            retention=_LOG_RETENTION_COUNT,
            compression="gz",
            enqueue=True,
        )

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    for logger_name in muted_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
