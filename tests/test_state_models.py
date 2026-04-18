"""Tests for chrome_and_neon.state.models."""

from __future__ import annotations

import pytest

from chrome_and_neon.state.models import slugify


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
