"""Tests for chrome_and_neon.state.repo."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.openrouter import ChatResponse
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Scene, Turn
from chrome_and_neon.state.repo import (
    CampaignExistsError,
    CampaignInfo,
    create_campaign,
    ensure_open_session_and_scene,
    list_campaigns,
    record_turn,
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


def test_record_turn_starts_ordinal_at_one(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turn = record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="Rain drums on the dumpster.",
            chat_response=ChatResponse(
                content="Rain drums on the dumpster.",
                model="anthropic/claude-haiku-4.5",
                prompt_tokens=120,
                completion_tokens=40,
                finish_reason="stop",
            ),
        )
        assert turn.ordinal == 1
        assert turn.scene_id == scene_id
        assert turn.narration == "Rain drums on the dumpster."
        assert turn.model == "anthropic/claude-haiku-4.5"
        assert turn.prompt_tokens == 120
        assert turn.completion_tokens == 40
        assert turn.finish_reason == "stop"
    finally:
        engine.dispose()


def test_record_turn_increments_ordinal_per_scene(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        resp = ChatResponse(
            content="ok", model="m", prompt_tokens=1, completion_tokens=1
        )
        t1 = record_turn(
            engine, scene_id=scene_id, player_input=None, narration="a", chat_response=resp
        )
        t2 = record_turn(
            engine, scene_id=scene_id, player_input="go", narration="b", chat_response=resp
        )
        t3 = record_turn(
            engine, scene_id=scene_id, player_input="fight", narration="c", chat_response=resp
        )
        assert [t1.ordinal, t2.ordinal, t3.ordinal] == [1, 2, 3]
        assert t2.player_input == "go"
    finally:
        engine.dispose()


def test_record_turn_persists_across_engine_reopen(tmp_path: Path) -> None:
    """The round trip that proves persistence actually works."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="first narration",
            chat_response=ChatResponse(content="first narration", model="m"),
        )
    finally:
        engine.dispose()

    engine2 = open_engine(tmp_path, "neon-dreams")
    try:
        with SASession(engine2) as db:
            turns = db.exec(select(Turn).order_by(Turn.ordinal)).all()
        assert len(turns) == 1
        assert turns[0].narration == "first narration"
    finally:
        engine2.dispose()
