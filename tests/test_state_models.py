"""Tests for chrome_and_neon.state.models."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from chrome_and_neon.state.models import (
    NPC,
    Campaign,
    MemoryRecord,
    Scene,
    Session,
    Turn,
    ValidationAttempt,
    slugify,
)


class TestSlugify:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("Neon Dreams", "neon-dreams"),
            ("  Neon   Dreams  ", "neon-dreams"),
            ("Watson's Kabuki!!", "watsons-kabuki"),
            ("CHROME_DEN", "chrome-den"),
            ("déjà vu", "deja-vu"),
            ("---a---b---", "a-b"),
            ("42nd Street", "42nd-street"),
        ],
    )
    def test_slugifies(self, name: str, expected: str) -> None:
        assert slugify(name) == expected

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            slugify("")

    def test_rejects_only_punctuation(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            slugify("!!!---???")


class TestSchemaInstantiation:
    def test_campaign_defaults(self) -> None:
        c = Campaign(slug="neon-dreams", name="Neon Dreams")
        assert c.slug == "neon-dreams"
        assert c.name == "Neon Dreams"
        assert c.id is None  # not assigned until insert
        assert isinstance(c.created_at, datetime)
        assert c.created_at.tzinfo is UTC

    def test_session_defaults(self) -> None:
        s = Session(campaign_id=1)
        assert s.campaign_id == 1
        assert s.ended_at is None
        assert isinstance(s.started_at, datetime)

    def test_scene_defaults(self) -> None:
        s = Scene(session_id=1, title="Alley behind Chrome Den")
        assert s.title == "Alley behind Chrome Den"
        assert s.description is None  # optional longer text
        assert s.ended_at is None

    def test_turn_defaults(self) -> None:
        t = Turn(scene_id=1, ordinal=1, narration="Rain drums...")
        assert t.player_input is None
        assert t.model == ""  # filled by record_turn
        assert t.prompt_tokens == 0
        assert t.completion_tokens == 0
        assert t.finish_reason is None

    def test_turn_summarized_at_default_none(self) -> None:
        # Nullable + indexed flag added for M6 summarizer; default None means
        # "not yet rolled into a summary".
        t = Turn(scene_id=1, ordinal=1, narration="x")
        assert t.summarized_at is None

    def test_turn_speaker_npc_slug_default_none(self) -> None:
        # M7: None = DM narration (pre-M7 status quo); a slug = that NPC spoke
        # this turn.
        t = Turn(scene_id=1, ordinal=1, narration="x")
        assert t.speaker_npc_slug is None

    def test_turn_speaker_npc_slug_nullable(self) -> None:
        col = Turn.__table__.columns["speaker_npc_slug"]
        assert col.nullable is True


class TestNPC:
    def test_table_name_and_fields(self) -> None:
        assert NPC.__tablename__ == "npc"
        names = {col.name for col in NPC.__table__.columns}
        assert names == {
            "id",
            "slug",
            "name",
            "role",
            "pronouns",
            "personality_notes",
            "dossier_text",
            "model_override",
            "retired_at",
            "temperature_override",
            "created_at",
        }

    def test_pronouns_required(self) -> None:
        """Pronouns are a structured field, not inferred from dossier prose.

        SQLModel `table=True` classes skip Pydantic's __init__ validation, so
        we test the schema via model_validate which does run validators. At
        the application layer, repo.create_npc re-checks pronouns with an
        explicit non-empty assertion."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            NPC.model_validate(
                {
                    "slug": "kai",
                    "name": "Kai",
                    "role": "netrunner",
                    "dossier_text": "x",
                    # pronouns omitted -- must fail
                }
            )

    def test_pronouns_stored(self) -> None:
        npc = NPC(
            slug="kai",
            name="Kai",
            role="netrunner",
            pronouns="they/them",
            personality_notes="Talks fast when stressed; corpo-wary.",
            dossier_text="x",
        )
        assert npc.pronouns == "they/them"

    def test_personality_notes_stored(self) -> None:
        """personality_notes is DM-side tone guidance, NOT validator canon.
        Stored verbatim on NPC row, passed to DM prompt via NpcSummary.
        Empty string is valid (dossier with no personality hints)."""
        npc = NPC(
            slug="kai",
            name="Kai",
            role="netrunner",
            pronouns="they/them",
            personality_notes="",  # trivial dossier yields empty string
            dossier_text="x",
        )
        assert npc.personality_notes == ""

    def test_slug_indexed_and_unique(self) -> None:
        col = NPC.__table__.columns["slug"]
        assert col.unique is True
        assert col.index is True

    def test_minimal_instantiation(self) -> None:
        npc = NPC(
            slug="maya",
            name="Maya Luxembourg",
            role="fixer",
            pronouns="she/her",
            personality_notes="Gruff and cautious.",
            dossier_text="Runs a shop out of The Afterlife.",
        )
        assert npc.slug == "maya"
        assert npc.name == "Maya Luxembourg"
        assert npc.role == "fixer"
        assert npc.pronouns == "she/her"
        assert npc.model_override is None
        assert npc.temperature_override is None
        assert isinstance(npc.created_at, datetime)
        assert npc.created_at.tzinfo is UTC

    def test_slug_accepts_hyphens_and_digits(self) -> None:
        # NPC.slug regex is enforced at repo.create_npc time (see
        # test_state_repo.py / test_state_npc.py) — the model itself takes any
        # string. This test documents that the shape {lowercase, digits, hyphens}
        # is the intended valid form.
        npc = NPC(
            slug="rex-42",
            name="Rex 42",
            role="solo",
            pronouns="he/him",
            personality_notes="",
            dossier_text="An old solo.",
        )
        assert npc.slug == "rex-42"

    def test_model_and_temperature_overrides(self) -> None:
        npc = NPC(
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


class TestValidationAttempt:
    def test_table_name_and_fields(self) -> None:
        assert ValidationAttempt.__tablename__ == "validation_attempt"
        names = {col.name for col in ValidationAttempt.__table__.columns}
        assert names == {
            "id",
            "scene_id",
            "turn_id",
            "attempt_ordinal",
            "rejected_narration",
            "category",
            "reason",
            "citation_book",
            "citation_page",
            "citation_section",
            "validator_model",
            "created_at",
            "validator_reasoning",
            "raw_validator_completion",
        }

    def test_turn_id_nullable(self) -> None:
        col = ValidationAttempt.__table__.columns["turn_id"]
        assert col.nullable is True

    def test_citation_fields_nullable(self) -> None:
        for name in ("citation_book", "citation_page", "citation_section"):
            col = ValidationAttempt.__table__.columns[name]
            assert col.nullable is True

    def test_rejects_zero_ordinal(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ValidationAttempt(
                scene_id=1,
                attempt_ordinal=0,  # ge=1 validator should reject
                rejected_narration="x",
                category="meta_break",
                reason="x",
                validator_model="m",
            )


class TestMemoryRecord:
    def test_table_name_and_fields(self) -> None:
        assert MemoryRecord.__tablename__ == "memory_record"
        names = {col.name for col in MemoryRecord.__table__.columns}
        assert names == {
            "id",
            "chroma_id",
            "memory_type",
            "campaign_slug",
            "session_id",
            "scene_id",
            "turn_id_first",
            "turn_id_last",
            "subject",
            "fact_category",
            "observation_kind",
            "npc_id",
            "superseded_by_id",
            "text",
            "embedding_model",
            "created_at",
        }

    def test_episodic_minimal(self) -> None:
        # Episodic records only need the universally-required fields; all
        # the per-type narrowing fields stay None.
        m = MemoryRecord(
            chroma_id="ep-abc123",
            memory_type="episodic",
            campaign_slug="neon-dreams",
            text="The party met Maya at the Chrome Den.",
            embedding_model="mxbai-embed-large",
        )
        assert m.id is None
        assert m.subject is None
        assert m.fact_category is None
        assert m.observation_kind is None
        assert m.npc_id is None
        assert m.superseded_by_id is None
        assert isinstance(m.created_at, datetime)
        assert m.created_at.tzinfo is UTC

    def test_semantic_with_fact_category(self) -> None:
        m = MemoryRecord(
            chroma_id="se-def456",
            memory_type="semantic",
            campaign_slug="neon-dreams",
            subject="Maya Chen",
            fact_category="npc",
            text="Maya Chen runs a ripperdoc clinic in Watson.",
            embedding_model="mxbai-embed-large",
        )
        assert m.memory_type == "semantic"
        assert m.subject == "Maya Chen"
        assert m.fact_category == "npc"
        assert m.observation_kind is None
        assert m.npc_id is None

    def test_npc_observation(self) -> None:
        m = MemoryRecord(
            chroma_id="np-ghi789",
            memory_type="npc",
            campaign_slug="neon-dreams",
            npc_id="maya-chen",
            observation_kind="about_pc",
            subject="maya-chen",
            text="The PC paid in eddies, didn't haggle.",
            embedding_model="mxbai-embed-large",
        )
        assert m.memory_type == "npc"
        assert m.npc_id == "maya-chen"
        assert m.observation_kind == "about_pc"
        assert m.subject == "maya-chen"
        assert m.fact_category is None

    def test_supersession_field(self) -> None:
        # Supersession is by chroma_id (string), NOT a DB foreign key —
        # Chroma is the source of truth for vector identity.
        m = MemoryRecord(
            chroma_id="se-newer",
            memory_type="semantic",
            campaign_slug="neon-dreams",
            subject="Maya Chen",
            fact_category="npc",
            superseded_by_id="se-newest",
            text="Maya Chen owes the PC a favor.",
            embedding_model="mxbai-embed-large",
        )
        assert m.superseded_by_id == "se-newest"
