"""Configuration loaders for Chrome & Neon.

Three layers:
- `EnvSettings`  — secrets and environment switches (from `.env` / OS env).
- `ModelsConfig` — per-role model routing (from `config/models.toml`).
- `CampaignConfig` — game-wide knobs (from `config/campaign.toml`).

`Settings.load()` bundles all three for use by the rest of the application.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "CampaignConfig",
    "EmbedderConfig",
    "EnvSettings",
    "MemoryConfig",
    "ModelsConfig",
    "RagConfig",
    "RoleModel",
    "SessionConfig",
    "Settings",
    "ValidatorConfig",
    "load_campaign_config",
    "load_models_config",
]


# ---------------------------------------------------------------------------
# Environment (.env / OS env)
# ---------------------------------------------------------------------------


class EnvSettings(BaseSettings):
    """Values sourced from `.env` or real environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openrouter_api_key: str = Field(
        description="Required: your OpenRouter API key (https://openrouter.ai/keys).",
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    chrome_neon_data_dir: Path = Path("./data")
    chrome_neon_log_level: str = "INFO"


# ---------------------------------------------------------------------------
# Per-role model config (config/models.toml)
# ---------------------------------------------------------------------------


class RoleModel(BaseModel):
    """Model routing + sampling parameters for one agent role."""

    model: str
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)


class EmbedderConfig(BaseModel):
    """Config for the RAG embedder (see `chrome_and_neon.rag.embedder`).

    `api_key` is a dummy by default — Ollama accepts any non-empty string.
    Set `base_url` + `model` to match the running Ollama instance and the
    pulled embedding model.
    """

    base_url: str
    model: str
    dim: int = Field(ge=1)
    batch_size: int = Field(default=64, ge=1)
    api_key: str = "ollama"


class ModelsConfig(BaseModel):
    """Per-role routing for all agent roles.

    Chat roles (dm / npc / validator / summarizer) use `RoleModel`. The
    embedder has a different shape (`EmbedderConfig`) because it runs
    through Ollama's OpenAI-compatible `/v1/embeddings` endpoint.
    """

    dm: RoleModel
    npc: RoleModel
    validator: RoleModel
    summarizer: RoleModel
    dossier_extractor: RoleModel
    embedder: EmbedderConfig


def load_models_config(path: Path) -> ModelsConfig:
    """Load and validate `config/models.toml`."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    roles = data.get("roles", {})
    if not roles:
        raise ValueError(f"{path} is missing a [roles] table")
    return ModelsConfig(**roles)


# ---------------------------------------------------------------------------
# Campaign config (config/campaign.toml)
# ---------------------------------------------------------------------------


class ValidatorConfig(BaseModel):
    max_retries: int = Field(default=3, ge=0)


class RagConfig(BaseModel):
    top_k: int = Field(default=6, ge=1)


class MemoryConfig(BaseModel):
    summarize_scene_after_tokens: int = Field(default=4000, ge=100)
    hot_scene_summaries: int = Field(default=4, ge=0)


class SessionConfig(BaseModel):
    consolidate_on_end: bool = True


class NpcConfig(BaseModel):
    """NPC-scene scaling knobs (M7.5 N+)."""

    # When the campaign has more active (non-retired) NPCs than this limit,
    # the orchestrator picks the most relevant subset per turn rather than
    # flooding the DM prompt. Each NPC in `seeded_npcs` costs ~60 prompt
    # tokens of pronouns/personality + potentially dossier-canon lookups,
    # so beyond ~20 the prompt bloat and per-turn cost become significant.
    # Set to a very large number (e.g. 1000) to disable the filter.
    context_limit: int = Field(default=20, ge=1)


class CampaignConfig(BaseModel):
    validator: ValidatorConfig = Field(default_factory=ValidatorConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    npc: NpcConfig = Field(default_factory=NpcConfig)


def load_campaign_config(path: Path) -> CampaignConfig:
    """Load and validate `config/campaign.toml`."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return CampaignConfig(**data)


# ---------------------------------------------------------------------------
# Top-level settings bundle
# ---------------------------------------------------------------------------


def _project_root() -> Path:
    # src/chrome_and_neon/config.py -> project root is two parents up from src/
    return Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    """The unified config bundle used across the app."""

    env: EnvSettings
    models: ModelsConfig
    campaign: CampaignConfig

    @classmethod
    def load(
        cls,
        *,
        env: EnvSettings | None = None,
        models_path: Path | None = None,
        campaign_path: Path | None = None,
    ) -> Settings:
        """Load all config from disk (env, models.toml, campaign.toml).

        In tests, pass `env=EnvSettings(openrouter_api_key="test")` to bypass
        the `.env` lookup.
        """
        root = _project_root()
        models_path = models_path or root / "config" / "models.toml"
        campaign_path = campaign_path or root / "config" / "campaign.toml"
        return cls(
            env=env if env is not None else EnvSettings(),  # type: ignore[call-arg]
            models=load_models_config(models_path),
            campaign=load_campaign_config(campaign_path),
        )
