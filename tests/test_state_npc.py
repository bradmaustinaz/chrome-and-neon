"""Tests for NPC CRUD in chrome_and_neon.state.repo (M7 A3)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import NPC, Turn
from chrome_and_neon.state.repo import (
    create_campaign,
    create_npc,
    ensure_open_session_and_scene,
    get_npc_by_slug,
    list_npcs,
    record_turn,
    retire_npc,
    unretire_npc,
    update_npc,
)


def test_create_npc_and_fetch_by_slug(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        npc = create_npc(
            engine,
            slug="maya",
            name="Maya Luxembourg",
            role="fixer",
            pronouns="she/her",
            personality_notes="Gruff; wary of strangers.",
            dossier_text="Runs a shop out of The Afterlife.",
        )
        assert npc.id is not None
        assert npc.slug == "maya"
        assert npc.name == "Maya Luxembourg"
        assert npc.role == "fixer"
        assert npc.dossier_text == "Runs a shop out of The Afterlife."
        assert npc.model_override is None
        assert npc.temperature_override is None

        fetched = get_npc_by_slug(engine, "maya")
        assert fetched is not None
        assert fetched.id == npc.id
        assert fetched.name == "Maya Luxembourg"
    finally:
        engine.dispose()


def test_create_npc_rejects_duplicate_slug(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya Luxembourg",
            role="fixer",
            pronouns="she/her",
            personality_notes="",
            dossier_text="x",
        )
        with pytest.raises(IntegrityError):
            create_npc(
                engine,
                slug="maya",
                name="Different Maya",
                role="tech",
                pronouns="she/her",
                dossier_text="y",
            )
    finally:
        engine.dispose()


def test_create_npc_rejects_empty_pronouns(tmp_path: Path) -> None:
    """Pronouns required: empty string or whitespace-only must raise."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        for bad in ("", "   ", "\t"):
            with pytest.raises(ValueError, match="pronouns"):
                create_npc(
                    engine,
                    slug="anna",
                    name="Anna",
                    role="netrunner",
                    pronouns=bad,
                    personality_notes="",
                    dossier_text="x",
                )
    finally:
        engine.dispose()


def test_create_npc_validates_slug_regex(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        for bad in ("Maya", "maya_luxe", "maya luxe", "", "maya.luxe"):
            with pytest.raises(ValueError, match="slug"):
                create_npc(
                    engine,
                    slug=bad,
                    name="x",
                    role="y",
                    pronouns="they/them",
                    personality_notes="",
                    dossier_text="z",
                )
    finally:
        engine.dispose()


def test_create_npc_accepts_slug_with_digits_and_hyphens(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        npc = create_npc(
            engine,
            slug="rex-42",
            name="Rex 42",
            role="solo",
            pronouns="he/him",
            personality_notes="",
            dossier_text="x",
        )
        assert npc.slug == "rex-42"
    finally:
        engine.dispose()


def test_create_npc_stores_optional_overrides(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        npc = create_npc(
            engine,
            slug="rex",
            name="Rex Chen",
            role="solo",
            pronouns="he/him",
            personality_notes="",
            dossier_text="x",
            model_override="anthropic/claude-opus-4-7",
            temperature_override=0.5,
        )
        assert npc.model_override == "anthropic/claude-opus-4-7"
        assert npc.temperature_override == 0.5

        # Round-trip through a fresh SASession.
        with SASession(engine) as db:
            row = db.scalars(select(NPC).where(NPC.slug == "rex")).one()
        assert row.model_override == "anthropic/claude-opus-4-7"
        assert row.temperature_override == 0.5
    finally:
        engine.dispose()


def test_list_npcs_empty_on_fresh_campaign(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        assert list_npcs(engine) == []
    finally:
        engine.dispose()


def test_list_npcs_sorted_by_slug(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        create_npc(
            engine,
            slug="rex",
            name="Rex",
            role="solo",
            pronouns="he/him",
            personality_notes="",
            dossier_text="x",
        )
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            personality_notes="",
            dossier_text="x",
        )
        create_npc(
            engine,
            slug="anna",
            name="Anna",
            role="netrunner",
            pronouns="they/them",
            personality_notes="",
            dossier_text="x",
        )

        npcs = list_npcs(engine)
        assert [n.slug for n in npcs] == ["anna", "maya", "rex"]
    finally:
        engine.dispose()


def test_get_npc_by_slug_missing_returns_none(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        assert get_npc_by_slug(engine, "does-not-exist") is None
    finally:
        engine.dispose()


def test_record_turn_with_speaker_npc_slug_roundtrip(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turn = record_turn(
            engine,
            scene_id=scene_id,
            player_input="Got my chip?",
            narration='"Here, choom."',
            model="anthropic/claude-haiku-4.5",
            speaker_npc_slug="maya",
        )
        assert turn.speaker_npc_slug == "maya"

        with SASession(engine) as db:
            row = db.get(Turn, turn.id)
            assert row is not None
            assert row.speaker_npc_slug == "maya"
    finally:
        engine.dispose()


def test_record_turn_default_speaker_is_none(tmp_path: Path) -> None:
    """Pre-M7 callers pass no speaker_npc_slug; default must stay None (DM narration)."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        _, scene_id = ensure_open_session_and_scene(engine)
        turn = record_turn(
            engine,
            scene_id=scene_id,
            player_input=None,
            narration="The alley is quiet.",
            model="m",
        )
        assert turn.speaker_npc_slug is None
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# NPC retirement (M7.5 N+)
# ---------------------------------------------------------------------------


def _seed_two_npcs(tmp_path: Path) -> None:
    """Create a campaign with Maya + Rex seeded."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )
        create_npc(
            engine,
            slug="rex",
            name="Rex",
            role="solo",
            pronouns="he/him",
            dossier_text="y",
        )
    finally:
        engine.dispose()


def test_retire_npc_sets_retired_at(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        retired = retire_npc(engine, "rex")
        assert retired.retired_at is not None
    finally:
        engine.dispose()


def test_retire_npc_is_idempotent(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        first = retire_npc(engine, "rex")
        stamp = first.retired_at
        second = retire_npc(engine, "rex")
        # Second call must not bump the timestamp forward.
        assert second.retired_at == stamp
    finally:
        engine.dispose()


def test_retire_npc_raises_on_unknown_slug(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        with pytest.raises(ValueError, match="no NPC with slug"):
            retire_npc(engine, "does-not-exist")
    finally:
        engine.dispose()


def test_list_npcs_excludes_retired_by_default(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        retire_npc(engine, "rex")
        active = list_npcs(engine)
        assert [n.slug for n in active] == ["maya"]
    finally:
        engine.dispose()


def test_list_npcs_include_retired_returns_all(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        retire_npc(engine, "rex")
        all_npcs = list_npcs(engine, include_retired=True)
        assert [n.slug for n in all_npcs] == ["maya", "rex"]
    finally:
        engine.dispose()


def test_unretire_npc_restores(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        retire_npc(engine, "rex")
        restored = unretire_npc(engine, "rex")
        assert restored.retired_at is None
        active = list_npcs(engine)
        assert {n.slug for n in active} == {"maya", "rex"}
    finally:
        engine.dispose()


def test_unretire_npc_is_idempotent_on_active(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        # Rex is already active; unretire is a no-op.
        npc = unretire_npc(engine, "rex")
        assert npc.retired_at is None
    finally:
        engine.dispose()


def test_unretire_npc_raises_on_unknown_slug(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        with pytest.raises(ValueError, match="no NPC with slug"):
            unretire_npc(engine, "does-not-exist")
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# NPC update (M7.5 N+)
# ---------------------------------------------------------------------------


def test_update_npc_dossier_text(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        updated = update_npc(engine, slug="rex", dossier_text="new rex dossier")
        assert updated.dossier_text == "new rex dossier"
        # Other fields untouched.
        assert updated.name == "Rex"
        assert updated.role == "solo"
    finally:
        engine.dispose()


def test_update_npc_partial_update_leaves_others(tmp_path: Path) -> None:
    """Passing None for a field must leave its existing value."""
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        before = get_npc_by_slug(engine, "rex")
        assert before is not None
        before_dossier = before.dossier_text
        updated = update_npc(engine, slug="rex", pronouns="they/them")
        assert updated.pronouns == "they/them"
        assert updated.dossier_text == before_dossier
    finally:
        engine.dispose()


def test_update_npc_clear_overrides(tmp_path: Path) -> None:
    """`clear_*` flags must remove overrides, distinct from None=unchanged."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        create_npc(
            engine,
            slug="rex",
            name="Rex",
            role="solo",
            pronouns="he/him",
            dossier_text="x",
            model_override="anthropic/claude-opus-4.7",
            temperature_override=0.5,
        )
        updated = update_npc(
            engine,
            slug="rex",
            clear_model_override=True,
            clear_temperature_override=True,
        )
        assert updated.model_override is None
        assert updated.temperature_override is None
    finally:
        engine.dispose()


def test_update_npc_raises_on_unknown_slug(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        with pytest.raises(ValueError, match="no NPC with slug"):
            update_npc(engine, slug="does-not-exist", dossier_text="x")
    finally:
        engine.dispose()


def test_update_npc_rejects_empty_pronouns(tmp_path: Path) -> None:
    _seed_two_npcs(tmp_path)
    engine = open_engine(tmp_path, "neon-dreams")
    try:
        with pytest.raises(ValueError, match="pronouns"):
            update_npc(engine, slug="rex", pronouns="   ")
    finally:
        engine.dispose()
