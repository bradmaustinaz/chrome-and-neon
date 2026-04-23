"""CLI tests for narrate's validator integration (M5)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select
from typer.testing import CliRunner

from chrome_and_neon.cli import app
from chrome_and_neon.openrouter import ChatResponse, OpenRouterClient
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Turn, ValidationAttempt


def _dm_json(narration: str) -> str:
    """DM JSON envelope helper (M7 D7)."""
    return json.dumps({"narration": narration, "delegated_lines": []})


runner = CliRunner()


@pytest.fixture()
def data_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CHROME_NEON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-used")
    monkeypatch.setattr(
        "chrome_and_neon.cli._rag_query_fn",
        lambda text, *, chunk_types, top_k: [],
        raising=False,
    )
    monkeypatch.setattr(
        "chrome_and_neon.cli._memory_query_fn",
        lambda text, *, top_k: ([], []),
        raising=False,
    )
    return tmp_path


def _chat_script(contents: list[str]):
    calls = iter(contents)

    def _fake(**kwargs: object) -> ChatResponse:
        return ChatResponse(
            content=next(calls),
            model=str(kwargs["model"]),
            prompt_tokens=1,
            completion_tokens=1,
            finish_reason="stop",
        )

    return _fake


def test_narrate_exhaustion_exits_nonzero_and_writes_orphans(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    # DM + validator alternate: 4 DM calls, 4 validator rejections.
    script = [
        _dm_json("narration A"),
        (
            '{"reasoning":"meta break in narration A",'
            '"verdict":{"kind":"fail","category":"meta_break",'
            '"reason":"r1","citation":null}}'
        ),
        _dm_json("narration B"),
        (
            '{"reasoning":"meta break in narration B",'
            '"verdict":{"kind":"fail","category":"meta_break",'
            '"reason":"r2","citation":null}}'
        ),
        _dm_json("narration C"),
        (
            '{"reasoning":"meta break in narration C",'
            '"verdict":{"kind":"fail","category":"meta_break",'
            '"reason":"r3","citation":null}}'
        ),
        _dm_json("narration D"),
        (
            '{"reasoning":"meta break in narration D",'
            '"verdict":{"kind":"fail","category":"meta_break",'
            '"reason":"r4","citation":null}}'
        ),
    ]
    fake = _chat_script(script)

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene."])

    assert result.exit_code != 0
    combined = result.output + (result.stderr or "")
    assert "exhausted" in combined.lower()
    assert "meta_break" in combined

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(db.scalars(select(ValidationAttempt)))
    finally:
        engine.dispose()
    assert turns == []
    assert len(attempts) == 4
    for a in attempts:
        assert a.turn_id is None


def test_narrate_protocol_error_exits_nonzero(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    # DM returns valid JSON envelope; validator returns non-JSON garbage.
    script = [_dm_json("some narration"), "not json at all"]
    fake = _chat_script(script)

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene."])

    assert result.exit_code != 0
    out = result.output + (result.stderr or "")
    assert "validator" in out.lower()
    assert "malformed" in out.lower() or "json" in out.lower()
