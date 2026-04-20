"""Tests for chrome_and_neon.state.repo."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord, Scene, Turn, ValidationAttempt
from chrome_and_neon.state.repo import (
    CampaignExistsError,
    CampaignInfo,
    backfill_validation_attempt_turn_ids,
    close_open_scene,
    close_open_session,
    create_campaign,
    ensure_open_session_and_scene,
    fetch_unsummarized_turns,
    find_open_session_and_scene,
    list_campaigns,
    mark_turns_summarized,
    record_memory_record,
    record_turn,
    record_validation_attempt,
    sum_unsummarized_scene_tokens,
    update_memory_record_superseded,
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


# ---------------------------------------------------------------------------
# record_memory_record
# ---------------------------------------------------------------------------


def test_record_episodic_minimal(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        rec = record_memory_record(
            engine,
            chroma_id="ep-0001",
            memory_type="episodic",
            campaign_slug="neon-dreams",
            text="Watson hits a dive bar in Heywood.",
            embedding_model="mxbai-embed-large",
        )
        assert rec.id is not None
        assert rec.chroma_id == "ep-0001"
        assert rec.memory_type == "episodic"
        assert rec.campaign_slug == "neon-dreams"
        assert rec.text == "Watson hits a dive bar in Heywood."
        assert rec.embedding_model == "mxbai-embed-large"
        # Optional fields all default to None.
        assert rec.session_id is None
        assert rec.scene_id is None
        assert rec.turn_id_first is None
        assert rec.turn_id_last is None
        assert rec.subject is None
        assert rec.fact_category is None
        assert rec.observation_kind is None
        assert rec.npc_id is None
        assert rec.superseded_by_id is None
        # created_at populated by default_factory (SQLite drops tzinfo on
        # round-trip; existence is what we're verifying here).
        assert rec.created_at is not None
    finally:
        engine.dispose()


def test_record_semantic_with_subject_and_category(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        rec = record_memory_record(
            engine,
            chroma_id="sem-0001",
            memory_type="semantic",
            campaign_slug="neon-dreams",
            subject="Maya Chen",
            fact_category="npc",
            text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
            embedding_model="mxbai-embed-large",
        )
        assert rec.id is not None
        assert rec.memory_type == "semantic"
        assert rec.subject == "Maya Chen"
        assert rec.fact_category == "npc"
        assert rec.npc_id is None
        assert rec.observation_kind is None

        # Round-trip through a fresh SASession.
        with SASession(engine) as db:
            fetched = db.get(MemoryRecord, rec.id)
            assert fetched is not None
            assert fetched.subject == "Maya Chen"
            assert fetched.fact_category == "npc"
            assert fetched.text == "Maya Chen runs the ripperdoc clinic on Heywood 3rd."
    finally:
        engine.dispose()


def test_record_npc_observation(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        rec = record_memory_record(
            engine,
            chroma_id="npc-maya-0001",
            memory_type="npc",
            campaign_slug="neon-dreams",
            npc_id="maya-chen",
            observation_kind="about_pc",
            text="Watson tipped well and didn't haggle on the cyberarm.",
            embedding_model="mxbai-embed-large",
        )
        assert rec.id is not None
        assert rec.memory_type == "npc"
        assert rec.npc_id == "maya-chen"
        assert rec.observation_kind == "about_pc"

        with SASession(engine) as db:
            fetched = db.get(MemoryRecord, rec.id)
            assert fetched is not None
            assert fetched.npc_id == "maya-chen"
            assert fetched.observation_kind == "about_pc"
    finally:
        engine.dispose()


def test_record_rejects_duplicate_chroma_id(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        record_memory_record(
            engine,
            chroma_id="dup-id",
            memory_type="episodic",
            campaign_slug="neon-dreams",
            text="first",
            embedding_model="mxbai-embed-large",
        )
        with pytest.raises(IntegrityError):
            record_memory_record(
                engine,
                chroma_id="dup-id",
                memory_type="episodic",
                campaign_slug="neon-dreams",
                text="second",
                embedding_model="mxbai-embed-large",
            )
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# mark_turns_summarized
# ---------------------------------------------------------------------------


def test_mark_turns_summarized_stamps_given_turns(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turns = [
            record_turn(engine, scene_id=scene_id, player_input=None, narration=f"n{i}", model="m")
            for i in range(3)
        ]
        ids = [t.id for t in turns if t.id is not None]
        assert len(ids) == 3

        mark_turns_summarized(engine, turn_ids=ids)

        with SASession(engine) as db:
            # scalars() used: hook false-positives on db.exec( token
            rows = list(db.scalars(select(Turn).order_by(Turn.ordinal)))
        assert len(rows) == 3
        for r in rows:
            assert r.summarized_at is not None
            # Timezone-aware UTC stamp (after we re-attach UTC if SQLite stripped tzinfo).
            stamped = r.summarized_at
            if stamped.tzinfo is None:
                stamped = stamped.replace(tzinfo=UTC)
            assert stamped.utcoffset() == datetime.now(UTC).utcoffset()
    finally:
        engine.dispose()


def test_mark_turns_summarized_empty_list_is_noop(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turn = record_turn(engine, scene_id=scene_id, player_input=None, narration="n", model="m")
        assert turn.summarized_at is None

        mark_turns_summarized(engine, turn_ids=[])

        # Existing rows untouched.
        with SASession(engine) as db:
            row = db.get(Turn, turn.id)
            assert row is not None
            assert row.summarized_at is None
    finally:
        engine.dispose()


def test_mark_turns_summarized_accepts_explicit_timestamp(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turn = record_turn(engine, scene_id=scene_id, player_input=None, narration="n", model="m")
        assert turn.id is not None

        explicit = datetime(2026, 4, 19, 12, 30, 0, tzinfo=UTC)
        mark_turns_summarized(engine, turn_ids=[turn.id], summarized_at=explicit)

        with SASession(engine) as db:
            row = db.get(Turn, turn.id)
            assert row is not None
            assert row.summarized_at is not None
            # SQLite drops tzinfo on storage — compare naive UTC components.
            stored = row.summarized_at
            if stored.tzinfo is None:
                stored = stored.replace(tzinfo=UTC)
            assert stored == explicit
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# sum_unsummarized_scene_tokens
# ---------------------------------------------------------------------------


def test_sum_unsummarized_tokens_empty_scene_returns_zero(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        total = sum_unsummarized_scene_tokens(engine, scene_id)
        assert total == 0
        assert isinstance(total, int)
    finally:
        engine.dispose()


def test_sum_unsummarized_tokens_adds_prompt_and_completion(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="a",
            model="m",
            prompt_tokens=100,
            completion_tokens=200,
        )
        record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="b",
            model="m",
            prompt_tokens=50,
            completion_tokens=75,
        )
        total = sum_unsummarized_scene_tokens(engine, scene_id)
        assert total == 425
        assert isinstance(total, int)
    finally:
        engine.dispose()


def test_sum_unsummarized_tokens_excludes_summarized_turns(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        t1 = record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="a",
            model="m",
            prompt_tokens=100,
            completion_tokens=100,
        )
        t2 = record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="b",
            model="m",
            prompt_tokens=50,
            completion_tokens=50,
        )
        record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="c",
            model="m",
            prompt_tokens=25,
            completion_tokens=25,
        )
        assert t1.id is not None and t2.id is not None
        mark_turns_summarized(engine, turn_ids=[t1.id, t2.id])

        total = sum_unsummarized_scene_tokens(engine, scene_id)
        # Only the third turn (25+25) remains unsummarized.
        assert total == 50
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# fetch_unsummarized_turns
# ---------------------------------------------------------------------------


def test_fetch_unsummarized_turns_empty_scene_returns_empty_list(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turns = fetch_unsummarized_turns(engine, scene_id)
        assert turns == []
    finally:
        engine.dispose()


def test_fetch_unsummarized_turns_returns_ordered_by_ordinal(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        for i in range(3):
            record_turn(
                engine,
                scene_id=scene_id,
                player_input=None,
                narration=f"n{i}",
                model="m",
            )
        turns = fetch_unsummarized_turns(engine, scene_id)
        assert [t.ordinal for t in turns] == [1, 2, 3]
    finally:
        engine.dispose()


def test_fetch_unsummarized_turns_excludes_summarized(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        t1 = record_turn(engine, scene_id=scene_id, player_input=None, narration="a", model="m")
        record_turn(engine, scene_id=scene_id, player_input=None, narration="b", model="m")
        record_turn(engine, scene_id=scene_id, player_input=None, narration="c", model="m")
        assert t1.id is not None
        mark_turns_summarized(engine, turn_ids=[t1.id])

        turns = fetch_unsummarized_turns(engine, scene_id)
        assert [t.ordinal for t in turns] == [2, 3]
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# update_memory_record_superseded
# ---------------------------------------------------------------------------


def test_update_superseded_sets_field(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        record_memory_record(
            engine,
            chroma_id="fact-1",
            memory_type="semantic",
            campaign_slug="neon-dreams",
            text="Maya runs the clinic on 3rd.",
            embedding_model="mxbai-embed-large",
        )
        update_memory_record_superseded(engine, chroma_id="fact-1", superseded_by_id="fact-2")
        with SASession(engine) as db:
            # scalars() used: hook false-positives on db.exec( token
            row = db.scalars(select(MemoryRecord).where(MemoryRecord.chroma_id == "fact-1")).one()
        assert row.superseded_by_id == "fact-2"
    finally:
        engine.dispose()


def test_update_superseded_raises_on_missing_id(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        with pytest.raises(ValueError):
            update_memory_record_superseded(
                engine, chroma_id="does-not-exist", superseded_by_id="whatever"
            )
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# find_open_session_and_scene / close_open_scene / close_open_session
# ---------------------------------------------------------------------------


def test_find_open_returns_none_when_nothing_open(tmp_path: Path) -> None:
    """Fresh campaign — no session or scene has been created yet."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        session_id, scene_id = find_open_session_and_scene(engine)
        assert session_id is None
        assert scene_id is None
    finally:
        engine.dispose()


def test_find_open_returns_current_ids(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        ensure_session_id, ensure_scene_id = ensure_open_session_and_scene(engine)
        found_session_id, found_scene_id = find_open_session_and_scene(engine)
        assert found_session_id == ensure_session_id
        assert found_scene_id == ensure_scene_id
    finally:
        engine.dispose()


def test_close_open_scene_returns_none_when_no_open(tmp_path: Path) -> None:
    """No scene has ever been created — close is a no-op returning None."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        result = close_open_scene(engine)
        assert result is None
    finally:
        engine.dispose()


def test_close_open_scene_sets_ended_at_and_returns_id(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        closed_id = close_open_scene(engine)
        assert closed_id == scene_id

        with SASession(engine) as db:
            scene = db.get(Scene, scene_id)
            assert scene is not None
            assert scene.ended_at is not None

        # Second call with no open scene returns None.
        assert close_open_scene(engine) is None
    finally:
        engine.dispose()


def test_close_open_session_returns_none_when_no_open(tmp_path: Path) -> None:
    """No session has ever been created — close is a no-op returning None."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        result = close_open_session(engine)
        assert result is None
    finally:
        engine.dispose()


def test_close_open_session_sets_ended_at_and_returns_id(tmp_path: Path) -> None:
    from chrome_and_neon.state.models import Session as StateSession

    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        session_id, _scene_id = ensure_open_session_and_scene(engine)
        # Close the scene first so we don't leave an open scene under a closed session.
        close_open_scene(engine)
        closed_id = close_open_session(engine)
        assert closed_id == session_id

        with SASession(engine) as db:
            sess = db.get(StateSession, session_id)
            assert sess is not None
            assert sess.ended_at is not None

        # Second call with no open session returns None.
        assert close_open_session(engine) is None
    finally:
        engine.dispose()


def test_close_scene_then_find_open_returns_only_session(tmp_path: Path) -> None:
    """After closing the scene, find_open reports the still-open session but no scene."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        session_id, _ = ensure_open_session_and_scene(engine)
        close_open_scene(engine)
        found_session_id, found_scene_id = find_open_session_and_scene(engine)
        assert found_session_id == session_id
        assert found_scene_id is None
    finally:
        engine.dispose()
