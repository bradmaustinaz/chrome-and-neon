"""Tests for chrome_and_neon.config."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from chrome_and_neon.config import (
    CampaignConfig,
    EnvSettings,
    ModelsConfig,
    RoleModel,
    Settings,
    load_campaign_config,
    load_models_config,
)

# ---------------------------------------------------------------------------
# EnvSettings
# ---------------------------------------------------------------------------


def test_env_settings_accepts_explicit_api_key() -> None:
    env = EnvSettings(openrouter_api_key="sk-test")  # type: ignore[call-arg]
    assert env.openrouter_api_key == "sk-test"
    assert env.openrouter_base_url == "https://openrouter.ai/api/v1"


def test_env_settings_overrides_are_honored() -> None:
    env = EnvSettings(  # type: ignore[call-arg]
        openrouter_api_key="sk-test",
        openrouter_base_url="http://localhost:8080/v1",
        chrome_neon_log_level="DEBUG",
    )
    assert env.openrouter_base_url == "http://localhost:8080/v1"
    assert env.chrome_neon_log_level == "DEBUG"


# ---------------------------------------------------------------------------
# ModelsConfig
# ---------------------------------------------------------------------------


def test_load_models_config_from_project_toml() -> None:
    """The shipped config/models.toml loads cleanly and has all required roles."""
    root = Path(__file__).resolve().parents[1]
    cfg = load_models_config(root / "config" / "models.toml")
    for role in ("dm", "npc", "validator", "summarizer", "embedder"):
        assert getattr(cfg, role) is not None
    # Validator must be low-temperature for determinism (project decision, Core CLAUDE.md).
    assert cfg.validator.temperature == 0.0


def test_models_config_rejects_missing_role(tmp_path: Path) -> None:
    # Missing "summarizer"
    p = tmp_path / "models.toml"
    p.write_text(
        "\n".join(
            [
                "[roles.dm]",
                'model = "test/dm"',
                "[roles.npc]",
                'model = "test/npc"',
                "[roles.validator]",
                'model = "test/v"',
                "[roles.embedder]",
                'model = "test/e"',
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_models_config(p)


def test_models_config_rejects_missing_roles_table(tmp_path: Path) -> None:
    p = tmp_path / "models.toml"
    p.write_text("# empty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing a \\[roles\\] table"):
        load_models_config(p)


def test_role_model_temperature_bounds() -> None:
    with pytest.raises(ValidationError):
        RoleModel(model="x", temperature=3.0)  # > 2.0
    with pytest.raises(ValidationError):
        RoleModel(model="x", temperature=-0.1)


def test_role_model_max_tokens_positive() -> None:
    with pytest.raises(ValidationError):
        RoleModel(model="x", max_tokens=0)


# ---------------------------------------------------------------------------
# CampaignConfig
# ---------------------------------------------------------------------------


def test_load_campaign_config_from_project_toml() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_campaign_config(root / "config" / "campaign.toml")
    assert cfg.validator.max_retries == 3
    assert cfg.rag.top_k == 6


def test_campaign_config_defaults_when_empty(tmp_path: Path) -> None:
    p = tmp_path / "campaign.toml"
    p.write_text("", encoding="utf-8")
    cfg = load_campaign_config(p)
    assert cfg.validator.max_retries == 3  # default
    assert cfg.rag.top_k == 6
    assert cfg.session.consolidate_on_end is True


# ---------------------------------------------------------------------------
# Settings.load
# ---------------------------------------------------------------------------


def test_settings_load_with_injected_env() -> None:
    settings = Settings.load(env=EnvSettings(openrouter_api_key="sk-test"))  # type: ignore[call-arg]
    assert isinstance(settings.models, ModelsConfig)
    assert isinstance(settings.campaign, CampaignConfig)
    assert settings.env.openrouter_api_key == "sk-test"


def test_settings_load_accepts_custom_paths(tmp_path: Path) -> None:
    models_p = tmp_path / "models.toml"
    models_p.write_text(
        "\n".join(
            [
                "[roles.dm]",
                'model = "custom/dm"',
                "[roles.npc]",
                'model = "custom/npc"',
                "[roles.validator]",
                'model = "custom/v"',
                "temperature = 0.0",
                "[roles.summarizer]",
                'model = "custom/s"',
                "[roles.embedder]",
                'model = "custom/e"',
            ]
        ),
        encoding="utf-8",
    )
    campaign_p = tmp_path / "campaign.toml"
    campaign_p.write_text("[validator]\nmax_retries = 5\n", encoding="utf-8")
    settings = Settings.load(
        env=EnvSettings(openrouter_api_key="sk-test"),  # type: ignore[call-arg]
        models_path=models_p,
        campaign_path=campaign_p,
    )
    assert settings.models.dm.model == "custom/dm"
    assert settings.campaign.validator.max_retries == 5
