"""Structured logging for SCQR.

Loggers live under the ``scqr`` namespace. Log records may carry an ``event``
name and a ``data`` mapping (passed through ``extra``) which the JSON-lines file
handler writes verbatim, making decision logs machine-readable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

ROOT_LOGGER = "scqr"


def get_logger(name: str) -> logging.Logger:
    if not name.startswith(ROOT_LOGGER):
        name = f"{ROOT_LOGGER}.{name}"
    return logging.getLogger(name)


class _ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return f"{record.levelname:<7} {record.getMessage()}"


class JsonLinesFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if event:
            payload["event"] = event
        data = getattr(record, "data", None)
        if data:
            payload["data"] = data
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", jsonl_path: str | Path | None = None) -> logging.Logger:
    """Configure the ``scqr`` logger (idempotent: replaces handlers it previously installed)."""
    logger = logging.getLogger(ROOT_LOGGER)
    # the logger passes everything the file needs; the console handler filters to ``level``
    logger.setLevel(logging.DEBUG if jsonl_path is not None else level.upper())
    for h in list(logger.handlers):
        if getattr(h, "_scqr_handler", False):
            logger.removeHandler(h)
            h.close()
    console = logging.StreamHandler()
    console.setLevel(level.upper())
    console.setFormatter(_ConsoleFormatter())
    console._scqr_handler = True  # type: ignore[attr-defined]
    logger.addHandler(console)
    if jsonl_path is not None:
        Path(jsonl_path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(jsonl_path, mode="w", encoding="utf-8")
        fh.setFormatter(JsonLinesFormatter())
        fh.setLevel(logging.DEBUG)
        fh._scqr_handler = True  # type: ignore[attr-defined]
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, level: int, message: str, event: str, **data: Any) -> None:
    """Log ``message`` with a structured ``event`` name and payload."""
    logger.log(level, message, extra={"event": event, "data": data})
