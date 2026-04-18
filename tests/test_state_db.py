"""Tests for chrome_and_neon.state.db."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text
from sqlmodel import Session as SASession

from chrome_and_neon.state.db import (
    campaign_db_path,
    init_db,
    open_engine,
)


def test_campaign_db_path_resolves_under_data_dir(tmp_path: Path) -> None:
    p = campaign_db_path(tmp_path, "neon-dreams")
    assert p == tmp_path / "campaigns" / "neon-dreams" / "state.db"


def test_open_engine_creates_parent_dirs(tmp_path: Path) -> None:
    engine = open_engine(tmp_path, "neon-dreams")
    db_path = campaign_db_path(tmp_path, "neon-dreams")
    assert db_path.parent.is_dir()
    engine.dispose()


def test_init_db_creates_tables(tmp_path: Path) -> None:
    engine = open_engine(tmp_path, "neon-dreams")
    init_db(engine)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ).all()
    table_names = {row[0] for row in rows}
    assert {"campaign", "session", "scene", "turn"}.issubset(table_names)
    engine.dispose()


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    engine = open_engine(tmp_path, "neon-dreams")
    init_db(engine)
    init_db(engine)  # second call must not raise
    engine.dispose()


def test_open_session_partial_unique_index(tmp_path: Path) -> None:
    """At most one session row with ended_at IS NULL per campaign."""
    from chrome_and_neon.state.models import Campaign, Session, utcnow

    engine = open_engine(tmp_path, "neon-dreams")
    init_db(engine)
    with SASession(engine) as db:
        c = Campaign(slug="neon-dreams", name="Neon Dreams")
        db.add(c)
        db.commit()
        db.refresh(c)
        assert c.id is not None

        s1 = Session(campaign_id=c.id)
        db.add(s1)
        db.commit()

        # Attempting a second open session must violate the partial unique index.
        db.add(Session(campaign_id=c.id))
        with pytest.raises(Exception) as exc_info:
            db.commit()
        assert "unique" in str(exc_info.value).lower()
        db.rollback()

        # Close the first session, then a new open one is allowed.
        db.refresh(s1)
        s1.ended_at = utcnow()
        db.add(s1)
        db.commit()

        db.add(Session(campaign_id=c.id))
        db.commit()  # should succeed
    engine.dispose()
