"""Tests for chrome_and_neon.state.repo."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session as SASession

from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Scene
from chrome_and_neon.state.repo import (
    CampaignExistsError,
    CampaignInfo,
    create_campaign,
    ensure_open_session_and_scene,
    list_campaigns,
)


def test_create_campaign_creates_db_and_row(tmp_path: Path) -> None:
    info: CampaignInfo = create_campaign(tmp_path, name="Neon Dreams")
    assert info.slug == "neon-dreams"
    assert info.name == "Neon Dreams"
    assert (tmp_path / "campaigns" / "neon-dreams" / "state.db").is_file()


def test_create_campaign_rejects_collision(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    with pytest.raises(CampaignExistsError):
        create_campaign(tmp_path, name="Neon Dreams")


def test_create_campaign_explicit_slug_overrides(tmp_path: Path) -> None:
    info = create_campaign(tmp_path, name="Neon Dreams", slug="custom-slug")
    assert info.slug == "custom-slug"
    assert (tmp_path / "campaigns" / "custom-slug" / "state.db").is_file()


def test_list_campaigns_empty(tmp_path: Path) -> None:
    assert list_campaigns(tmp_path) == []


def test_list_campaigns_returns_slug_and_name(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    create_campaign(tmp_path, name="Watson's Hustle")
    infos = list_campaigns(tmp_path)
    by_slug = {i.slug: i for i in infos}
    assert by_slug["neon-dreams"].name == "Neon Dreams"
    assert by_slug["watsons-hustle"].name == "Watson's Hustle"


def test_list_campaigns_skips_non_campaign_dirs(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    (tmp_path / "campaigns" / ".junk").mkdir()
    (tmp_path / "campaigns" / "no_db_here").mkdir()
    infos = list_campaigns(tmp_path)
    assert [i.slug for i in infos] == ["neon-dreams"]


def test_ensure_open_creates_session_and_scene(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        session_id, scene_id = ensure_open_session_and_scene(engine)
        assert session_id >= 1
        assert scene_id >= 1
    finally:
        engine.dispose()


def test_ensure_open_reuses_existing(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        first = ensure_open_session_and_scene(engine)
        second = ensure_open_session_and_scene(engine)
        assert first == second  # same session + scene, not a second open one
    finally:
        engine.dispose()


def test_ensure_open_scene_has_default_title(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        with SASession(engine) as db:
            scene = db.get(Scene, scene_id)
            assert scene is not None
            assert scene.title == "Opening Scene"
    finally:
        engine.dispose()
