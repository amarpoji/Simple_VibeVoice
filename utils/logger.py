"""
utils/logger.py
───────────────
Centralised logging for the whole project.

All modules should import the logger from here so that every log
message ends up in the same place with a consistent format.

Usage
-----
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Something happened")
    logger.error("Something broke: {err}", err=e)
"""

import logging
import sys
from pathlib import Path

from loguru import logger as _loguru_logger

# ── Configure loguru to also forward records to the stdlib ──────────────
# This means 3rd-party libraries that use stdlib `logging` (e.g. transformers)
# will also appear in our pretty loguru output.

class _InterceptHandler(logging.Handler):
    """Forwards stdlib log records to loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        # Find the corresponding loguru level
        try:
            level = _loguru_logger.level(record.levelname).name
        except ValueError:
            level = str(record.levelno)

        # Walk the call stack to find the real caller
        frame, depth = sys._getframe(6), 6
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back  # type: ignore[assignment]
            depth += 1

        _loguru_logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def _setup_logging(log_level: str = "INFO", log_file: str | None = None) -> None:
    """
    Configure loguru:
      - pretty coloured output to stderr
      - optional plain-text file sink
      - intercept stdlib logging
    """
    # Remove loguru's default handler so we can add our own
    _loguru_logger.remove()

    # Console sink — human-friendly colours
    _loguru_logger.add(
        sys.stderr,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # Optional file sink — useful for debugging long runs
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        _loguru_logger.add(
            log_file,
            level=log_level,
            rotation="10 MB",   # start a new file after 10 MB
            retention="7 days",  # keep logs for 7 days
            enqueue=True,        # thread-safe write
        )

    # Intercept stdlib logging (transformers, huggingface_hub, etc.)
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)


def get_logger(name: str):
    """
    Return a loguru logger bound to *name*.

    Parameters
    ----------
    name : str
        Typically pass ``__name__`` from the calling module.

    Returns
    -------
    loguru.Logger
        A logger instance with ``{name}`` bound as extra context.
    """
    return _loguru_logger.bind(name=name)


# ── Bootstrap logging when this module is first imported ────────────────
import os

_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
_LOG_FILE  = os.getenv("LOG_FILE")   # e.g. "logs/vibevoicer.log"

_setup_logging(log_level=_LOG_LEVEL, log_file=_LOG_FILE)
