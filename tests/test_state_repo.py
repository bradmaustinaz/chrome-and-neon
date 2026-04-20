"""Tests for chrome_and_neon.state.repo."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Scene, Turn, ValidationAttempt
from chrome_and_neon.state.repo import (
    CampaignExistsError,
    CampaignInfo,
    backfill_validation_attempt_turn_ids,
    create_campaign,
    ensure_open_session_and_scene,
    list_campaigns,
    record_turn,
    record_validation_attempt,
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
            model="anthropic/claude-haiku-4.5",
            prompt_tokens=120,
            completion_tokens=40,
            finish_reason="stop",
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
        t1 = record_turn(engine, scene_id=scene_id, player_input=None, narration="a", model="m")
        t2 = record_turn(engine, scene_id=scene_id, player_input="go", narration="b", model="m")
        t3 = record_turn(engine, scene_id=scene_id, player_input="fight", narration="c", model="m")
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
            model="m",
        )
    finally:
        engine.dispose()

    engine2 = open_engine(tmp_path, "neon-dreams")
    try:
        with SASession(engine2) as db:
            # scalars() used: hook false-positives on db.exec( token
            turns = list(db.scalars(select(Turn).order_by(Turn.ordinal)))
        assert len(turns) == 1
        assert turns[0].narration == "first narration"
    finally:
        engine2.dispose()


def test_record_validation_attempt_inserts_orphan_row(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        record_validation_attempt(
            engine,
            scene_id=scene_id,
            attempt_ordinal=1,
            rejected_narration="You hit the goon for 7 HP.",
            category="invented_outcome",
            reason="Mechanical result without a roll.",
            citation_book=None,
            citation_page=None,
            citation_section=None,
            validator_model="anthropic/claude-sonnet-4.6",
        )
        with SASession(engine) as db:
            # scalars() used: hook false-positives on db.exec( token
            rows = list(db.scalars(select(ValidationAttempt)))
        assert len(rows) == 1
        row = rows[0]
        assert row.turn_id is None
        assert row.attempt_ordinal == 1
        assert row.category == "invented_outcome"
        assert row.citation_book is None
        assert row.validator_model == "anthropic/claude-sonnet-4.6"
    finally:
        engine.dispose()


def test_record_validation_attempt_with_citation(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        record_validation_attempt(
            engine,
            scene_id=scene_id,
            attempt_ordinal=1,
            rejected_narration="...",
            category="rule_contradiction",
            reason="Armor doesn't work like that.",
            citation_book="Cyberpunk RED Core",
            citation_page=197,
            citation_section="Armor Stopping Power",
            validator_model="m",
        )
        with SASession(engine) as db:
            # scalars() used: hook false-positives on db.exec( token
            row = db.scalars(select(ValidationAttempt)).one()
        assert row.citation_book == "Cyberpunk RED Core"
        assert row.citation_page == 197
        assert row.citation_section == "Armor Stopping Power"
    finally:
        engine.dispose()


def test_backfill_sets_turn_id_for_matching_ordinals(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        for ord_ in (1, 2):
            record_validation_attempt(
                engine,
                scene_id=scene_id,
                attempt_ordinal=ord_,
                rejected_narration="x",
                category="meta_break",
                reason="x",
                citation_book=None,
                citation_page=None,
                citation_section=None,
                validator_model="m",
            )
        turn = record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="final pass",
            model="m",
        )
        assert turn.id is not None
        backfill_validation_attempt_turn_ids(
            engine,
            scene_id=scene_id,
            turn_id=turn.id,
            attempt_ordinals=[1, 2],
        )
        with SASession(engine) as db:
            # scalars() used: hook false-positives on db.exec( token
            stmt = select(ValidationAttempt).order_by(ValidationAttempt.attempt_ordinal)
            rows = list(db.scalars(stmt))
        assert [r.turn_id for r in rows] == [turn.id, turn.id]
    finally:
        engine.dispose()


def test_backfill_only_touches_matching_unclaimed_rows(tmp_path: Path) -> None:
    """A later narrate call that exhausts shouldn't grab earlier orphans."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)

        # First narrate (passes after 1 retry) — attempt 1.
        record_validation_attempt(
            engine,
            scene_id=scene_id,
            attempt_ordinal=1,
            rejected_narration="x",
            category="meta_break",
            reason="x",
            citation_book=None,
            citation_page=None,
            citation_section=None,
            validator_model="m",
        )
        turn = record_turn(engine, scene_id=scene_id, player_input=None, narration="t", model="m")
        assert turn.id is not None
        backfill_validation_attempt_turn_ids(
            engine, scene_id=scene_id, turn_id=turn.id, attempt_ordinals=[1]
        )

        # Second narrate (exhausts) — attempts 1..4 again, independent sequence.
        for ord_ in (1, 2, 3, 4):
            record_validation_attempt(
                engine,
                scene_id=scene_id,
                attempt_ordinal=ord_,
                rejected_narration="x",
                category="meta_break",
                reason="x",
                citation_book=None,
                citation_page=None,
                citation_section=None,
                validator_model="m",
            )
        # Exhaustion — no backfill.

        with SASession(engine) as db:
            # scalars() used: hook false-positives on db.exec( token
            rows = list(db.scalars(select(ValidationAttempt).order_by(ValidationAttempt.id)))
        # First row is backfilled; the four new rows are orphans.
        assert rows[0].turn_id == turn.id
        for r in rows[1:]:
            assert r.turn_id is None
    finally:
        engine.dispose()
