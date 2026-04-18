"""Tests for chrome_and_neon.rules.dice.

Page references are Core Rulebook v1.25.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from hypothesis import given
from hypothesis import strategies as st

from chrome_and_neon.rules.dice import (
    DV,
    D10Roll,
    SkillCheck,
    opposed,
    roll_d6,
    roll_d10,
    skill_check,
)


class FakeRng:
    """Deterministic RNG that returns values from a provided list in order."""

    def __init__(self, values: Iterable[int]) -> None:
        self._values = list(values)

    def randint(self, a: int, b: int) -> int:
        if not self._values:
            raise AssertionError(f"FakeRng exhausted (requested randint({a},{b}))")
        value = self._values.pop(0)
        assert a <= value <= b, f"FakeRng gave {value}, outside [{a},{b}]"
        return value


# --- DV constants (Core p. 129) -------------------------------------------------


def test_dv_values_match_book() -> None:
    assert DV.SIMPLE == 9
    assert DV.EVERYDAY == 13
    assert DV.DIFFICULT == 15
    assert DV.PROFESSIONAL == 17
    assert DV.HEROIC == 21
    assert DV.INCREDIBLE == 24
    assert DV.LEGENDARY == 29


# --- d10 mechanic ---------------------------------------------------------------


def test_normal_roll_has_no_explode_or_fumble() -> None:
    roll = roll_d10(FakeRng([5]))
    assert roll.natural == 5
    assert roll.explode is None
    assert roll.fumble is None
    assert roll.total == 5
    assert not roll.is_crit_success
    assert not roll.is_crit_failure


def test_crit_success_explodes() -> None:
    """Natural 10 triggers a single +d10 (Core p. 130)."""
    roll = roll_d10(FakeRng([10, 7]))
    assert roll.natural == 10
    assert roll.explode == 7
    assert roll.fumble is None
    assert roll.total == 17
    assert roll.is_crit_success
    assert not roll.is_crit_failure


def test_crit_failure_fumbles() -> None:
    """Natural 1 triggers a single -d10, subtracted from total (Core p. 130)."""
    roll = roll_d10(FakeRng([1, 6]))
    assert roll.natural == 1
    assert roll.fumble == 6
    assert roll.explode is None
    # natural=1, fumble=6: contribution is 1 - 6 = -5
    assert roll.total == -5
    assert roll.is_crit_failure
    assert not roll.is_crit_success


def test_crit_success_does_not_cascade() -> None:
    """A second natural 10 on the explode does NOT re-trigger (Core p. 130)."""
    roll = roll_d10(FakeRng([10, 10]))
    assert roll.natural == 10
    assert roll.explode == 10
    assert roll.total == 20  # 10 + 10, no second explode


def test_crit_failure_does_not_cascade() -> None:
    roll = roll_d10(FakeRng([1, 1]))
    assert roll.natural == 1
    assert roll.fumble == 1
    # 1 - 1 = 0
    assert roll.total == 0


def test_fumble_can_produce_negative_total() -> None:
    """Rolling 1 then 10: total is 1 - 10 = -9 (Core p. 130 allows defeat despite crit)."""
    roll = roll_d10(FakeRng([1, 10]))
    assert roll.total == -9


@given(seed=st.integers(min_value=0, max_value=10_000))
def test_hypothesis_natural_always_in_range(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(50):
        roll = roll_d10(rng)
        assert 1 <= roll.natural <= 10
        if roll.explode is not None:
            assert 1 <= roll.explode <= 10
        if roll.fumble is not None:
            assert 1 <= roll.fumble <= 10


@given(seed=st.integers(min_value=0, max_value=10_000))
def test_hypothesis_explode_only_on_10(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(50):
        roll = roll_d10(rng)
        if roll.explode is not None:
            assert roll.natural == 10
        if roll.fumble is not None:
            assert roll.natural == 1


@given(seed=st.integers(min_value=0, max_value=10_000))
def test_hypothesis_d6_in_range(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(50):
        assert 1 <= roll_d6(rng) <= 6


# --- Skill Check ----------------------------------------------------------------


def test_skill_check_success_vs_dv() -> None:
    # STAT 6 + Skill 4 + d10=5 = 15 vs DV 13
    result = skill_check(stat=6, skill_level=4, dv=DV.EVERYDAY, rng=FakeRng([5]))
    assert result.total == 15
    assert result.succeeded is True


def test_skill_check_failure_vs_dv() -> None:
    # STAT 3 + Skill 2 + d10=2 = 7 vs DV 13
    result = skill_check(stat=3, skill_level=2, dv=DV.EVERYDAY, rng=FakeRng([2]))
    assert result.total == 7
    assert result.succeeded is False


def test_skill_check_exact_dv_is_success() -> None:
    """Beating-or-matching the DV succeeds (STAT + Skill + 1d10 >= DV)."""
    # 6 + 3 + 4 = 13 = DV 13 → success
    result = skill_check(stat=6, skill_level=3, dv=DV.EVERYDAY, rng=FakeRng([4]))
    assert result.total == 13
    assert result.succeeded is True


def test_skill_check_with_negative_modifier() -> None:
    # 6 + 4 + (-2) + d10=5 = 13
    result = skill_check(stat=6, skill_level=4, modifier=-2, dv=DV.EVERYDAY, rng=FakeRng([5]))
    assert result.total == 13
    assert result.succeeded is True


def test_skill_check_with_positive_modifier() -> None:
    result = skill_check(stat=4, skill_level=2, modifier=3, dv=DV.EVERYDAY, rng=FakeRng([5]))
    assert result.total == 14
    assert result.succeeded is True


def test_skill_check_without_skill_uses_stat_only() -> None:
    """When you lack the skill, use STAT + d10 (skill_level=0). Core p. 130."""
    result = skill_check(stat=7, skill_level=0, dv=DV.SIMPLE, rng=FakeRng([3]))
    assert result.total == 10
    assert result.succeeded is True


def test_skill_check_crit_success_boosts_total() -> None:
    # STAT 4 + Skill 2 + nat10 + explode 5 = 4+2+10+5 = 21 ≥ DV 21
    result = skill_check(stat=4, skill_level=2, dv=DV.HEROIC, rng=FakeRng([10, 5]))
    assert result.total == 21
    assert result.roll.is_crit_success
    assert result.succeeded is True


def test_skill_check_crit_failure_can_succeed_anyway() -> None:
    """High skill + Critical Failure can still succeed — Core p. 130 sidebar."""
    # STAT 8 + Skill 10 + nat1 - fumble 2 = 8+10+1-2 = 17 ≥ DV 17
    result = skill_check(stat=8, skill_level=10, dv=DV.PROFESSIONAL, rng=FakeRng([1, 2]))
    assert result.total == 17
    assert result.roll.is_crit_failure
    assert result.succeeded is True


def test_skill_check_without_dv_has_no_success() -> None:
    result = skill_check(stat=5, skill_level=3, rng=FakeRng([5]))
    assert result.dv is None
    assert result.succeeded is None


def test_skill_check_stat_non_negative() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SkillCheck(stat=-1, skill_level=0, roll=D10Roll(natural=5))


# --- Opposed checks -------------------------------------------------------------


def _make(stat: int, skill: int, natural: int, modifier: int = 0) -> SkillCheck:
    return SkillCheck(
        stat=stat,
        skill_level=skill,
        modifier=modifier,
        roll=D10Roll(natural=natural),
    )


def test_opposed_attacker_wins_clearly() -> None:
    att = _make(stat=6, skill=4, natural=8)  # 18
    def_ = _make(stat=5, skill=3, natural=4)  # 12
    assert opposed(att, def_) is True


def test_opposed_defender_wins_clearly() -> None:
    att = _make(stat=3, skill=2, natural=4)  # 9
    def_ = _make(stat=6, skill=5, natural=7)  # 18
    assert opposed(att, def_) is False


def test_opposed_tie_goes_to_defender() -> None:
    """Core p. 129: 'In case of a tie, the Defender always wins.'"""
    att = _make(stat=6, skill=4, natural=5)  # 15
    def_ = _make(stat=5, skill=5, natural=5)  # 15
    assert opposed(att, def_) is False
