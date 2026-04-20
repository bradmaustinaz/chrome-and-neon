"""Tests for the persistence-aware CLI commands.

These tests set CHROME_NEON_DATA_DIR to a tmp_path so campaigns land
outside the real `./data/` dir.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select
from typer.testing import CliRunner

from chrome_and_neon.cli import app
from chrome_and_neon.openrouter import ChatResponse, OpenRouterClient
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Turn

runner = CliRunner()


@pytest.fixture()
def data_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CHROME_NEON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-used")
    return tmp_path


@pytest.fixture()
def stub_rag(monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_new_campaign_creates_db_and_sets_active(data_env: Path) -> None:
    result = runner.invoke(app, ["new-campaign", "Neon Dreams"])
    assert result.exit_code == 0, result.output
    assert "neon-dreams" in result.output
    assert (data_env / "campaigns" / "neon-dreams" / "state.db").is_file()
    assert (data_env / "campaigns" / ".active").read_text().strip() == "neon-dreams"


def test_new_campaign_collision_is_nonzero_exit(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])  # first
    result = runner.invoke(app, ["new-campaign", "Neon Dreams"])  # collide
    assert result.exit_code != 0
    assert "already exists" in result.output.lower()


def test_new_campaign_explicit_slug(data_env: Path) -> None:
    result = runner.invoke(app, ["new-campaign", "Neon Dreams", "--slug", "custom-one"])
    assert result.exit_code == 0
    assert (data_env / "campaigns" / "custom-one" / "state.db").is_file()


def test_list_campaigns_empty(data_env: Path) -> None:
    result = runner.invoke(app, ["list-campaigns"])
    assert result.exit_code == 0
    assert "no campaigns" in result.output.lower()


def test_list_campaigns_shows_each_with_active_marker(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "First Run"])
    runner.invoke(app, ["new-campaign", "Second Run"])
    # Second one is active (last `new-campaign` call set the pointer).
    result = runner.invoke(app, ["list-campaigns"])
    assert result.exit_code == 0
    assert "first-run" in result.output
    assert "second-run" in result.output
    # Active marker — we'll look for '*' next to the active slug.
    active_line = next(line for line in result.output.splitlines() if "second-run" in line)
    assert "*" in active_line


def _fake_chat(**kwargs: object) -> ChatResponse:
    """Stand-in for OpenRouterClient.chat.

    Routes by the system prompt so DM / validator / summarizer can all use
    JSON mode without colliding (M7 D7 — DM moved to JSON envelope output).
    """
    from chrome_and_neon.openrouter import ChatMessage

    messages: list[ChatMessage] = kwargs.get("messages", [])  # type: ignore[assignment]
    system_content = next((m.content for m in messages if m.role == "system"), "")
    if "Game Master" in system_content:
        return ChatResponse(
            content=(
                '{"narration":"The neon stutters. You smell ozone and coolant.",'
                '"delegated_lines":[]}'
            ),
            model=str(kwargs["model"]),
            prompt_tokens=42,
            completion_tokens=17,
            finish_reason="stop",
        )
    # Validator path (the only other JSON-mode caller in this test fixture).
    return ChatResponse(
        content='{"reasoning":"ok","verdict":{"kind":"pass"}}',
        model=str(kwargs["model"]),
        prompt_tokens=5,
        completion_tokens=3,
        finish_reason="stop",
    )


def test_narrate_writes_turn_to_active_campaign(data_env: Path, stub_rag: None) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: _fake_chat(**kw)):
        result = runner.invoke(
            app,
            ["narrate", "An empty alley under flickering neon."],
        )
    assert result.exit_code == 0, result.output
    assert "neon stutters" in result.output.lower()

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
    finally:
        engine.dispose()
    assert len(turns) == 1
    assert turns[0].ordinal == 1
    assert "neon stutters" in turns[0].narration.lower()


def test_narrate_requires_active_campaign(data_env: Path) -> None:
    """With no campaign created, narrate errors out clearly."""
    result = runner.invoke(app, ["narrate", "A scene."])
    assert result.exit_code != 0
    assert "no active campaign" in result.output.lower()


def test_narrate_campaign_flag_overrides_active(data_env: Path, stub_rag: None) -> None:
    runner.invoke(app, ["new-campaign", "First"])
    runner.invoke(app, ["new-campaign", "Second"])  # second is active

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: _fake_chat(**kw)):
        result = runner.invoke(
            app,
            ["narrate", "A scene.", "--campaign", "first"],
        )
    assert result.exit_code == 0, result.output

    engine = open_engine(data_env, "first")
    try:
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
    finally:
        engine.dispose()
    assert len(turns) == 1  # the --campaign flag routed to 'first', not 'second'
