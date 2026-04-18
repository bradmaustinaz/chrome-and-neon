"""Per-campaign SQLite engine, init_db, and partial-unique indices.

Layout: `<data_dir>/campaigns/<slug>/state.db`. One DB per campaign.

`init_db` creates tables via `SQLModel.metadata.create_all` AND adds two
partial unique indices that enforce "at most one open session/scene".
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, text
from sqlmodel import SQLModel, create_engine

from chrome_and_neon.state import models  # noqa: F401 — register tables with metadata

__all__ = [
    "campaign_db_path",
    "campaign_dir",
    "init_db",
    "open_engine",
]


def campaign_dir(data_dir: Path, slug: str) -> Path:
    """The per-campaign directory under `<data_dir>/campaigns/<slug>/`."""
    return data_dir / "campaigns" / slug


def campaign_db_path(data_dir: Path, slug: str) -> Path:
    """Path to the SQLite file for a campaign."""
    return campaign_dir(data_dir, slug) / "state.db"


def open_engine(data_dir: Path, slug: str) -> Engine:
    """Create (if missing) the campaign dir and return a SQLAlchemy engine.

    The engine is lazy — no tables are created here. Call `init_db` after.
    """
    db_path = campaign_db_path(data_dir, slug)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{db_path.as_posix()}"
    return create_engine(url, connect_args={"check_same_thread": False})


def init_db(engine: Engine) -> None:
    """Idempotently create all tables and open-row partial unique indices."""
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_session_open_per_campaign "
                "ON session(campaign_id) WHERE ended_at IS NULL"
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_scene_open_per_session "
                "ON scene(session_id) WHERE ended_at IS NULL"
            )
        )
