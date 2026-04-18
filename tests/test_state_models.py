"""Tests for chrome_and_neon.state.models."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from chrome_and_neon.state.models import Campaign, Scene, Session, Turn, slugify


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
