"""Tests for chrome_and_neon.state.models."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from chrome_and_neon.state.models import Campaign, Scene, Session, Turn, ValidationAttempt, slugify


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
