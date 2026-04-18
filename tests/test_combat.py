"""Tests for chrome_and_neon.rules.combat.

Page references are Core Rulebook v1.25 (+ Errata v1.25 where noted).
"""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from chrome_and_neon.rules.character import Stats
from chrome_and_neon.rules.combat import (
    BODY_CRIT_TABLE,
    CRITS_INCREASING_DEATH_SAVE_PENALTY,
    HEAD_CRIT_TABLE,
    AttackType,
    CritInjury,
    DamageRoll,
    HitLocation,
    WoundState,
    apply_damage,
    compute_wound_state,
    roll_critical_injury,
    roll_damage,
    roll_death_save,
    roll_initiative,
    wound_penalty,
)


class FakeRng:
    def __init__(self, values: Iterable[int]) -> None:
        self._values = list(values)

    def randint(self, a: int, b: int) -> int:
        if not self._values:
            raise AssertionError(f"FakeRng exhausted (requested randint({a},{b}))")
        v = self._values.pop(0)
        assert a <= v <= b, f"FakeRng gave {v}, outside [{a},{b}]"
        return v


# ---------------------------------------------------------------------------
# Wound State (Core p. 186)
# ---------------------------------------------------------------------------


def test_wound_state_healthy_at_full_hp() -> None:
    assert compute_wound_state(current_hp=40, max_hp=40) == WoundState.HEALTHY


def test_wound_state_lightly_wounded_below_max() -> None:
    assert compute_wound_state(current_hp=39, max_hp=40) == WoundState.LIGHTLY_WOUNDED


def test_wound_state_seriously_wounded_below_half_strict() -> None:
    """RAW: 'Less than 1/2 HP (round up)' — HP at threshold is still Lightly Wounded."""
    # max HP 40 → threshold = 20
    assert compute_wound_state(current_hp=20, max_hp=40) == WoundState.LIGHTLY_WOUNDED
    assert compute_wound_state(current_hp=19, max_hp=40) == WoundState.SERIOUSLY_WOUNDED


def test_wound_state_mortally_wounded_at_zero_or_below() -> None:
    assert compute_wound_state(current_hp=0, max_hp=40) == WoundState.MORTALLY_WOUNDED
    assert compute_wound_state(current_hp=-20, max_hp=40) == WoundState.MORTALLY_WOUNDED


def test_wound_state_dead_flag_overrides() -> None:
    assert compute_wound_state(current_hp=40, max_hp=40, dead=True) == WoundState.DEAD
    assert compute_wound_state(current_hp=-5, max_hp=40, dead=True) == WoundState.DEAD


def test_wound_penalties_match_book() -> None:
    # Core p. 186
    assert wound_penalty(WoundState.HEALTHY) == (0, 0)
    assert wound_penalty(WoundState.LIGHTLY_WOUNDED) == (0, 0)
    assert wound_penalty(WoundState.SERIOUSLY_WOUNDED) == (-2, 0)
    assert wound_penalty(WoundState.MORTALLY_WOUNDED) == (-4, -6)
    assert wound_penalty(WoundState.DEAD) == (0, 0)


# ---------------------------------------------------------------------------
# Initiative (Core p. 168)
# ---------------------------------------------------------------------------


def test_initiative_is_ref_plus_d10() -> None:
    stats = _stats(REF=7)
    total, roll = roll_initiative(stats, FakeRng([4]))
    assert roll.natural == 4
    assert total == 11  # 7 + 4


def test_initiative_handles_crit_explode_on_d10() -> None:
    """A natural 10 on initiative explodes per the standard d10 mechanic."""
    stats = _stats(REF=5)
    total, roll = roll_initiative(stats, FakeRng([10, 3]))
    assert roll.natural == 10
    assert roll.explode == 3
    assert total == 18  # 5 + 10 + 3


# ---------------------------------------------------------------------------
# DamageRoll (Core p. 187)
# ---------------------------------------------------------------------------


def test_damage_roll_total_sums_dice() -> None:
    dmg = DamageRoll(dice_rolled=[3, 5, 2])
    assert dmg.total == 10


def test_damage_roll_critical_on_two_sixes() -> None:
    dmg = DamageRoll(dice_rolled=[6, 6, 4])
    assert dmg.sixes == 2
    assert dmg.is_critical


def test_damage_roll_critical_on_more_than_two_sixes() -> None:
    dmg = DamageRoll(dice_rolled=[6, 6, 6, 2])
    assert dmg.sixes == 3
    assert dmg.is_critical


def test_damage_roll_not_critical_on_one_six() -> None:
    dmg = DamageRoll(dice_rolled=[6, 4, 3])
    assert dmg.sixes == 1
    assert not dmg.is_critical


def test_damage_roll_not_critical_on_no_sixes() -> None:
    dmg = DamageRoll(dice_rolled=[5, 4, 3])
    assert not dmg.is_critical


def test_roll_damage_uses_num_dice() -> None:
    # 5d6 with rigged rolls 5,4,6,2,6 = 23 (two 6s → crit)
    dmg = roll_damage(5, FakeRng([5, 4, 6, 2, 6]))
    assert dmg.dice_rolled == [5, 4, 6, 2, 6]
    assert dmg.total == 23
    assert dmg.is_critical


def test_roll_damage_rejects_zero_dice() -> None:
    with pytest.raises(ValueError):
        roll_damage(0)


# ---------------------------------------------------------------------------
# apply_damage (Core p. 186, p. 175 melee example, p. 170 aimed shot)
# ---------------------------------------------------------------------------


def test_ranged_damage_fully_absorbed_no_hp_no_ablation() -> None:
    """Armor fully blocks: no HP damage, no ablation (Errata p. 186)."""
    dmg = DamageRoll(dice_rolled=[3, 2])  # total 5
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.RANGED, armor_sp=11)
    assert result.damage_through == 0
    assert result.armor_ablated == 0
    assert result.total_hp_damage == 0


def test_ranged_damage_partial_penetration_ablates() -> None:
    """Any damage-through triggers ablation of the armor at that location."""
    dmg = DamageRoll(dice_rolled=[5, 5, 5])  # total 15
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.RANGED, armor_sp=11)
    assert result.damage_through == 4  # 15 - 11
    assert result.armor_ablated == 1


def test_ranged_damage_unarmored_no_ablation() -> None:
    """SP 0 → nothing to ablate."""
    dmg = DamageRoll(dice_rolled=[3, 4])  # total 7
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.RANGED, armor_sp=0)
    assert result.damage_through == 7
    assert result.armor_ablated == 0


def test_melee_halves_armor_round_up() -> None:
    """Melee attacks treat SP as ceil(SP/2) — Core p. 175 example: SP11 → SP6."""
    dmg = DamageRoll(dice_rolled=[4, 3])  # total 7
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.MELEE, armor_sp=11)
    assert result.effective_sp == 6  # ceil(11/2)
    assert result.damage_through == 1  # 7 - 6
    assert result.armor_ablated == 1


def test_melee_halves_armor_even_sp() -> None:
    dmg = DamageRoll(dice_rolled=[5, 4])  # 9
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.MELEE, armor_sp=12)
    assert result.effective_sp == 6  # 12/2
    assert result.damage_through == 3


def test_aimed_shot_head_doubles_damage_through() -> None:
    """Aimed Shot to head doubles damage that gets through head armor (Core p. 170)."""
    dmg = DamageRoll(dice_rolled=[4, 3, 4])  # 11
    result = apply_damage(
        damage_roll=dmg,
        attack_type=AttackType.RANGED,
        armor_sp=7,
        hit_location=HitLocation.HEAD,
    )
    # raw 11, SP 7 -> through 4, head x2 = 8
    assert result.damage_through == 8
    assert result.armor_ablated == 1


def test_aimed_shot_head_fully_absorbed_no_doubling() -> None:
    """If head armor fully absorbs, nothing to double."""
    dmg = DamageRoll(dice_rolled=[3, 2])  # 5
    result = apply_damage(
        damage_roll=dmg,
        attack_type=AttackType.RANGED,
        armor_sp=11,
        hit_location=HitLocation.HEAD,
    )
    assert result.damage_through == 0
    assert result.armor_ablated == 0


def test_critical_injury_adds_bonus_damage_even_when_absorbed() -> None:
    """Crit bonus damage bypasses armor (Core p. 187: 'regardless of if any damage got through')."""
    # Two 6s + a 2 = 14 total. Armor SP 15 fully absorbs.
    dmg = DamageRoll(dice_rolled=[6, 6, 2])
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.RANGED, armor_sp=15)
    assert result.damage_through == 0
    assert result.armor_ablated == 0  # no armor ablation per Errata p. 186
    assert result.critical_injury_triggered
    assert result.crit_bonus_damage == 5
    assert result.total_hp_damage == 5  # only the crit bonus


def test_critical_injury_bonus_stacks_with_damage_through() -> None:
    dmg = DamageRoll(dice_rolled=[6, 6, 5])  # 17 total, 2 sixes → crit
    result = apply_damage(damage_roll=dmg, attack_type=AttackType.RANGED, armor_sp=10)
    assert result.damage_through == 7  # 17 - 10
    assert result.crit_bonus_damage == 5
    assert result.total_hp_damage == 12
    assert result.armor_ablated == 1


# ---------------------------------------------------------------------------
# Critical Injury tables (Core p. 187-188)
# ---------------------------------------------------------------------------


def test_body_crit_table_complete() -> None:
    """All 2d6 results 2-12 map to distinct body crit entries."""
    assert set(BODY_CRIT_TABLE.keys()) == set(range(2, 13))
    assert len(set(BODY_CRIT_TABLE.values())) == 11


def test_head_crit_table_complete() -> None:
    assert set(HEAD_CRIT_TABLE.keys()) == set(range(2, 13))
    assert len(set(HEAD_CRIT_TABLE.values())) == 11


def test_body_crit_table_signature_entries() -> None:
    """Spot-check a few body crit entries against Core p. 187."""
    assert BODY_CRIT_TABLE[2] == CritInjury.DISMEMBERED_ARM
    assert BODY_CRIT_TABLE[7] == CritInjury.FOREIGN_OBJECT_BODY
    assert BODY_CRIT_TABLE[8] == CritInjury.BROKEN_LEG
    assert BODY_CRIT_TABLE[12] == CritInjury.DISMEMBERED_LEG


def test_head_crit_table_signature_entries() -> None:
    """Spot-check a few head crit entries against Core p. 188."""
    assert HEAD_CRIT_TABLE[2] == CritInjury.LOST_EYE
    assert HEAD_CRIT_TABLE[9] == CritInjury.CRACKED_SKULL
    assert HEAD_CRIT_TABLE[11] == CritInjury.CRUSHED_WINDPIPE
    assert HEAD_CRIT_TABLE[12] == CritInjury.LOST_EAR


def test_death_save_penalty_crits_count() -> None:
    """Exactly 11 crits increase Base Death Save Penalty (Core p. 187-188)."""
    # Body: 5 (Dismembered Arm, Dismembered Hand, Collapsed Lung, Spinal Injury, Dismembered Leg)
    # Head: 6 (Lost Eye, Brain Injury, Whiplash, Cracked Skull, Crushed Windpipe, Lost Ear)
    assert len(CRITS_INCREASING_DEATH_SAVE_PENALTY) == 11


def test_roll_crit_injury_body_returns_from_body_table() -> None:
    # Two d6 values 3 and 4 → total 7 → Foreign Object (Body)
    injury = roll_critical_injury(head=False, rng=FakeRng([3, 4]))
    assert injury == CritInjury.FOREIGN_OBJECT_BODY


def test_roll_crit_injury_head_returns_from_head_table() -> None:
    injury = roll_critical_injury(head=True, rng=FakeRng([5, 4]))
    assert injury == CritInjury.CRACKED_SKULL  # 9


def test_roll_crit_injury_rerolls_existing() -> None:
    # First roll: 3+4=7 → Foreign Object (already present, reroll)
    # Second roll: 5+5=10 → Spinal Injury (accept)
    injury = roll_critical_injury(
        head=False,
        existing_injuries={CritInjury.FOREIGN_OBJECT_BODY},
        rng=FakeRng([3, 4, 5, 5]),
    )
    assert injury == CritInjury.SPINAL_INJURY


# ---------------------------------------------------------------------------
# Death Saves (Core p. 188)
# ---------------------------------------------------------------------------


def test_death_save_survives_when_roll_under_body() -> None:
    # roll 3, BODY 7, penalty 0 → 3 < 7 → survived
    result = roll_death_save(body=7, rng=FakeRng([3]))
    assert result.roll == 3
    assert result.survived


def test_death_save_fails_when_roll_meets_body() -> None:
    # roll 7, BODY 7 → 7 is NOT < 7 → fail
    result = roll_death_save(body=7, rng=FakeRng([7]))
    assert not result.survived


def test_death_save_fails_when_roll_over_body() -> None:
    result = roll_death_save(body=5, rng=FakeRng([8]))
    assert not result.survived


def test_death_save_penalty_raises_required_roll() -> None:
    # roll 4, BODY 6, penalty 2 → 4+2 = 6 → not < 6 → fail
    result = roll_death_save(body=6, penalty=2, rng=FakeRng([4]))
    assert not result.survived
    # roll 3, BODY 6, penalty 2 → 3+2 = 5 → < 6 → survived
    result = roll_death_save(body=6, penalty=2, rng=FakeRng([3]))
    assert result.survived


def test_death_save_nat_10_auto_fails_despite_high_body() -> None:
    """Natural 10 on d10 is an automatic Death Save failure (Core p. 188)."""
    result = roll_death_save(body=10, rng=FakeRng([10]))
    assert result.roll == 10
    assert not result.survived


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stats(
    *,
    INT: int = 5,
    REF: int = 5,
    DEX: int = 5,
    TECH: int = 5,
    COOL: int = 5,
    WILL: int = 5,
    LUCK: int = 5,
    MOVE: int = 5,
    BODY: int = 5,
    EMP: int = 5,
) -> Stats:
    return Stats(
        INT=INT,
        REF=REF,
        DEX=DEX,
        TECH=TECH,
        COOL=COOL,
        WILL=WILL,
        LUCK=LUCK,
        MOVE=MOVE,
        BODY=BODY,
        EMP=EMP,
    )
