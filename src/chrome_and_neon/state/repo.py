"""CRUD free functions over campaign SQLite files.

No repo classes — just functions that take an Engine (or a data_dir + slug)
and do the thing. Matches the functional style of `rules/`.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.state.db import (
    campaign_db_path,
    init_db,
    open_engine,
)
from chrome_and_neon.state.models import Campaign, slugify

__all__ = [
    "CampaignExistsError",
    "CampaignInfo",
    "create_campaign",
    "list_campaigns",
]


class CampaignExistsError(Exception):
    """Raised when `create_campaign` would collide with an existing slug."""


class CampaignInfo(BaseModel):
    """Lightweight view of a campaign for listing / CLI output."""

    slug: str
    name: str


def create_campaign(
    data_dir: Path,
    *,
    name: str,
    slug: str | None = None,
) -> CampaignInfo:
    """Create a new campaign DB under `<data_dir>/campaigns/<slug>/state.db`.

    Raises `CampaignExistsError` if the slug collides with an existing campaign.
    """
    final_slug = slug if slug is not None else slugify(name)
    db_path = campaign_db_path(data_dir, final_slug)
    if db_path.exists():
        raise CampaignExistsError(f"campaign {final_slug!r} already exists at {db_path}")
    engine = open_engine(data_dir, final_slug)
    try:
        init_db(engine)
        with SASession(engine) as db:
            db.add(Campaign(slug=final_slug, name=name))
            db.commit()
    finally:
        engine.dispose()
    return CampaignInfo(slug=final_slug, name=name)


def list_campaigns(data_dir: Path) -> list[CampaignInfo]:
    """List all campaigns under `<data_dir>/campaigns/`.

    A directory is treated as a campaign if it contains a readable `state.db`
    with a `campaign` row. Other directories are silently skipped.
    """
    root = data_dir / "campaigns"
    if not root.is_dir():
        return []
    infos: list[CampaignInfo] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        db_path = entry / "state.db"
        if not db_path.is_file():
            continue
        engine = open_engine(data_dir, entry.name)
        try:
            with SASession(engine) as db:
                row = db.exec(select(Campaign)).first()
            if row is not None:
                infos.append(CampaignInfo(slug=row.slug, name=row.name))
        finally:
            engine.dispose()
    return infos
