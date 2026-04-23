"""Tests for chrome_and_neon.logging_setup.

Logging is separate from tracing: traces are per-turn JSONL files for full
debug reconstruction; logs are a process-wide scannable event stream
(errors, warnings, "DM turn started"-style milestones). Both ship together
in M7.5 N, but they answer different questions.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from chrome_and_neon.logging_setup import (
    JSON_FORMAT_VERSION,
    JsonLineFormatter,
    setup_logging,
)


def test_setup_returns_configured_logger(tmp_path: Path) -> None:
    log_path = tmp_path / "test.log"
    root = setup_logging(level="DEBUG", log_file=log_path, console=False)
    assert root.level == logging.DEBUG


def test_setup_idempotent_does_not_double_handlers(tmp_path: Path) -> None:
    """Calling setup_logging twice must NOT register duplicate handlers.

    Without this guard the CLI would write each log line twice after a
    `narrate` invocation inside a long-running session reuses the logger.
    """
    log_path = tmp_path / "test.log"
    setup_logging(level="INFO", log_file=log_path, console=False)
    root = setup_logging(level="INFO", log_file=log_path, console=False)
    # Exactly one file handler for the log_path + at most one console handler.
    file_handlers = [
        h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)
    ]
    assert len(file_handlers) == 1


def test_log_lines_are_json(tmp_path: Path) -> None:
    log_path = tmp_path / "test.log"
    setup_logging(level="DEBUG", log_file=log_path, console=False)

    logger = logging.getLogger("chrome_and_neon.test.sample")
    logger.info("hello from test")

    # Force flush on the rotating handler.
    for h in logging.getLogger().handlers:
        h.flush()

    contents = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert contents, "log file must have at least one line"
    parsed = json.loads(contents[-1])
    assert parsed["message"] == "hello from test"
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "chrome_and_neon.test.sample"
    assert "ts" in parsed
    assert parsed["format_version"] == JSON_FORMAT_VERSION


def test_log_respects_level(tmp_path: Path) -> None:
    log_path = tmp_path / "test.log"
    setup_logging(level="WARNING", log_file=log_path, console=False)

    logger = logging.getLogger("chrome_and_neon.test.level")
    logger.debug("should not appear")
    logger.info("also should not appear")
    logger.warning("this should appear")
    logger.error("this too")

    for h in logging.getLogger().handlers:
        h.flush()

    contents = log_path.read_text(encoding="utf-8").strip().splitlines()
    parsed = [json.loads(line) for line in contents]
    messages = [p["message"] for p in parsed]
    assert "should not appear" not in messages
    assert "also should not appear" not in messages
    assert "this should appear" in messages
    assert "this too" in messages


def test_json_formatter_includes_exception(tmp_path: Path) -> None:
    """Exceptions must serialize into the `exc_info` field for later parsing."""
    log_path = tmp_path / "test.log"
    setup_logging(level="DEBUG", log_file=log_path, console=False)

    logger = logging.getLogger("chrome_and_neon.test.exc")
    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("caught")

    for h in logging.getLogger().handlers:
        h.flush()

    contents = log_path.read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(contents[-1])
    assert last["message"] == "caught"
    assert "exc_info" in last
    assert "ValueError: boom" in last["exc_info"]


def test_json_formatter_handles_extra_fields() -> None:
    """`logger.info("x", extra={...})` fields must land in the JSON output."""
    formatter = JsonLineFormatter()
    record = logging.LogRecord(
        name="chrome_and_neon.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=0,
        msg="test",
        args=(),
        exc_info=None,
    )
    record.custom_field = "custom_value"
    out = formatter.format(record)
    parsed = json.loads(out)
    assert parsed.get("custom_field") == "custom_value"
