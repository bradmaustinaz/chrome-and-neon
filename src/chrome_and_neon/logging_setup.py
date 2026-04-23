"""Central logging configuration.

One JSON-line file handler (rotating) + optional WARNING-level console
handler. Called once from `cli.py` at process start.

This is the "scannable event stream" layer -- milestone events
("DM turn started"), errors, and warnings go here. For per-turn
debug reconstruction, use `chrome_and_neon.tracing.TraceWriter`
which writes full JSONL traces per turn.

Log level comes from `chrome_neon_log_level` env var (default INFO).
"""

from __future__ import annotations

import contextlib
import json
import logging
import logging.handlers
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "JSON_FORMAT_VERSION",
    "JsonLineFormatter",
    "setup_logging",
]


JSON_FORMAT_VERSION = 1
"""Bumped only when the JSON schema changes incompatibly. Downstream tools
parsing log lines check this field so a format change doesn't silently
break log analysis scripts."""


_STANDARD_LOGRECORD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
        "taskName",
    }
)


class JsonLineFormatter(logging.Formatter):
    """Formats each log record as a single JSON line.

    Extra fields passed via `logger.info(..., extra={"foo": "bar"})` land
    as top-level keys in the output. Exceptions serialize to `exc_info`.
    """

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "format_version": JSON_FORMAT_VERSION,
        }
        # Pull in any extras the caller added via `extra={...}`.
        for key, value in record.__dict__.items():
            if key in _STANDARD_LOGRECORD_ATTRS or key.startswith("_"):
                continue
            base[key] = value
        if record.exc_info:
            base["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(base, default=str, ensure_ascii=False)


_CONFIGURED_MARKER = "__chrome_neon_logging_configured__"


def setup_logging(
    *,
    level: str = "INFO",
    log_file: Path | None = None,
    console: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Install handlers on the root logger. Idempotent across calls.

    Args:
        level: root logger level (e.g. "INFO", "DEBUG"). Read from
            `chrome_neon_log_level` env var by the caller.
        log_file: where the JSONL log goes. Parent dir is created if
            missing. `None` disables file logging (useful in tests).
        console: whether to add a WARNING-level console handler.
        max_bytes: size threshold for rotating the file.
        backup_count: how many old rotated files to keep.
    """
    root = logging.getLogger()
    root.setLevel(level)

    # Idempotency: if we've already configured this process, swap out the
    # existing handlers for the fresh config rather than stacking new ones
    # on top. Detected via a marker on each handler we add.
    existing = [h for h in root.handlers if getattr(h, _CONFIGURED_MARKER, False)]
    for h in existing:
        root.removeHandler(h)
        # Never crash teardown -- a corrupt/closed handler object should
        # just be dropped.
        with contextlib.suppress(Exception):
            h.close()

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler: logging.Handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(JsonLineFormatter())
        file_handler.setLevel(level)
        setattr(file_handler, _CONFIGURED_MARKER, True)
        root.addHandler(file_handler)

    if console:
        console_handler: logging.Handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        console_handler.setLevel(logging.WARNING)
        setattr(console_handler, _CONFIGURED_MARKER, True)
        root.addHandler(console_handler)

    return root
