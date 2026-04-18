"""Tests for the persistence-aware CLI commands.

These tests set CHROME_NEON_DATA_DIR to a tmp_path so campaigns land
outside the real `./data/` dir.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from chrome_and_neon.cli import app

runner = CliRunner()


@pytest.fixture()
def data_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CHROME_NEON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-used")
    return tmp_path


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
