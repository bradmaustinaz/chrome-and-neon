"""Tests for chrome_and_neon.rules.character.

Page references are Core Rulebook v1.25 (+ Errata v1.25 where noted).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from chrome_and_neon.rules.character import (
    MULTI_INSTANCE_SKILLS,
    SKILL_REGISTRY,
    Character,
    Role,
    SkillCategory,
    Stat,
    Stats,
    derive_death_save,
    derive_max_hp,
    derive_max_humanity,
    derive_seriously_wounded_threshold,
    humanity_to_emp,
)

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


def test_ten_stats_enumerated() -> None:
    """All ten Primary STATs exist (Core p. 72)."""
    expected = {"INT", "REF", "DEX", "TECH", "COOL", "WILL", "LUCK", "MOVE", "BODY", "EMP"}
    assert {s.value for s in Stat} == expected


def test_ten_roles_enumerated() -> None:
    """All ten Roles exist (Core p. 29)."""
    expected = {
        "Rockerboy",
        "Solo",
        "Netrunner",
        "Tech",
        "Medtech",
        "Media",
        "Exec",
        "Lawman",
        "Fixer",
        "Nomad",
    }
    assert {r.value for r in Role} == expected


def test_nine_skill_categories() -> None:
    """Nine Skill Categories (Core p. 81)."""
    assert len(list(SkillCategory)) == 9


# ---------------------------------------------------------------------------
# Derived stat formulas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "will", "expected"),
    [
        # Spot-checks against the printed HP table on Core p. 79.
        (2, 2, 20),
        (2, 15, 55),
        (5, 5, 35),
        (6, 6, 40),
        (8, 8, 50),
        (10, 15, 75),
        (5, 10, 50),
        (2, 3, 25),
    ],
)
def test_max_hp_matches_book_table(body: int, will: int, expected: int) -> None:
    stats = _stats(BODY=body, WILL=will)
    assert derive_max_hp(stats) == expected


def test_seriously_wounded_is_half_hp_rounded_up() -> None:
    # HP 35 -> SW 18 (ceil(35/2))
    assert derive_seriously_wounded_threshold(35) == 18
    # HP 40 -> SW 20
    assert derive_seriously_wounded_threshold(40) == 20
    # HP 25 -> SW 13
    assert derive_seriously_wounded_threshold(25) == 13


def test_death_save_equals_body() -> None:
    stats = _stats(BODY=7)
    assert derive_death_save(stats) == 7


def test_max_humanity_is_ten_times_emp() -> None:
    assert derive_max_humanity(_stats(EMP=5)) == 50
    assert derive_max_humanity(_stats(EMP=8)) == 80


@pytest.mark.parametrize(
    ("humanity", "expected_emp"),
    [
        (100, 10),
        (80, 8),
        (44, 4),  # Core p. 80 example
        (39, 3),  # Core p. 80 example
        (10, 1),
        (9, 0),
        (0, 0),
        (-1, 0),  # cyberpsychosis caps EMP at 0
        (-50, 0),
    ],
)
def test_humanity_to_emp_matches_book_example(humanity: int, expected_emp: int) -> None:
    assert humanity_to_emp(humanity) == expected_emp


# ---------------------------------------------------------------------------
# Skill registry
# ---------------------------------------------------------------------------


def test_skill_registry_total_count() -> None:
    # 5 + 6 + 4 + 16 + 4 + 2 + 5 + 9 + 15 = 66 canonical skills on the character sheet.
    # (Errata-fixed sheet lists these exactly.)
    assert len(SKILL_REGISTRY) == 66


def test_control_skills_use_ref_per_errata() -> None:
    """ERRATA p. 452: all Control Skills use REF, not TECH."""
    control = [s for s in SKILL_REGISTRY.values() if s.category == SkillCategory.CONTROL]
    assert len(control) == 4  # Drive Land, Pilot Air, Pilot Sea, Riding
    for skill in control:
        assert skill.stat == Stat.REF, f"{skill.name} should be REF, got {skill.stat}"


def test_double_cost_skills_marked() -> None:
    """(x2) skills from Core p. 131-141 (post-errata)."""
    expected_x2 = {
        "Pilot Air Vehicle",
        "Martial Arts",
        "Autofire",
        "Heavy Weapons",
        "Demolitions",
        "Electronics/Security Tech",
        "Paramedic",
    }
    actual_x2 = {name for name, sd in SKILL_REGISTRY.items() if sd.double_cost}
    assert actual_x2 == expected_x2


def test_multi_instance_skills_declared() -> None:
    """Language and Local Expert are multi-instance per Core p. 131-135."""
    assert {"Language", "Local Expert"} == MULTI_INSTANCE_SKILLS


@pytest.mark.parametrize(
    ("skill_name", "expected_stat"),
    [
        ("Perception", Stat.INT),
        ("Concentration", Stat.WILL),
        ("Athletics", Stat.DEX),
        ("Endurance", Stat.WILL),
        ("Drive Land Vehicle", Stat.REF),  # errata
        ("Handgun", Stat.REF),
        ("Autofire", Stat.REF),
        ("Conversation", Stat.EMP),  # Social → EMP, not COOL
        ("Human Perception", Stat.EMP),
        ("Persuasion", Stat.COOL),
        ("Cybertech", Stat.TECH),
        ("Play Instrument", Stat.TECH),  # Performance that uses TECH, not COOL
        ("Acting", Stat.COOL),
    ],
)
def test_specific_skill_stat_mappings(skill_name: str, expected_stat: Stat) -> None:
    assert SKILL_REGISTRY[skill_name].stat == expected_stat


# ---------------------------------------------------------------------------
# Character model
# ---------------------------------------------------------------------------


def test_character_create_fills_hp_and_humanity_to_max() -> None:
    char = Character.create(
        name="V",
        stats=_stats(BODY=6, WILL=6, EMP=7),
        role=Role.SOLO,
    )
    assert char.current_hp == 40
    assert char.max_hp == 40
    assert char.current_humanity == 70
    assert char.max_humanity == 70
    assert char.effective_emp == 7
    assert char.death_save == 6
    assert char.seriously_wounded_threshold == 20


def test_character_skill_base_uses_linked_stat() -> None:
    char = Character.create(
        name="V",
        stats=_stats(REF=7, DEX=6),
        skills={"Handgun": 4, "Stealth": 3},
    )
    # Handgun is REF-linked
    assert char.skill_base("Handgun") == 11  # 7 + 4
    # Stealth is DEX-linked
    assert char.skill_base("Stealth") == 9  # 6 + 3


def test_character_skill_base_untrained_uses_stat_only() -> None:
    char = Character.create(name="V", stats=_stats(INT=6))
    assert char.skill_base("Perception") == 6
    assert char.skill_level("Perception") == 0


def test_character_skill_base_unknown_skill_raises() -> None:
    char = Character.create(name="V", stats=_stats())
    with pytest.raises(ValueError, match="Unknown skill"):
        char.skill_base("Fireball")


def test_character_multi_instance_skill_supported() -> None:
    char = Character.create(
        name="V",
        stats=_stats(INT=5),
        skills={"Language: Streetslang": 6, "Local Expert: Night City": 4},
    )
    assert char.skill_base("Language: Streetslang") == 11
    assert char.skill_base("Local Expert: Night City") == 9


def test_character_non_multi_instance_skill_rejects_colon_key() -> None:
    with pytest.raises(ValidationError):
        Character.create(
            name="V",
            stats=_stats(),
            skills={"Perception: Night Vision": 3},  # Perception is not multi-instance
        )


def test_character_negative_skill_level_rejected() -> None:
    with pytest.raises(ValidationError):
        Character.create(name="V", stats=_stats(), skills={"Perception": -1})


def test_character_unknown_skill_rejected_at_construction() -> None:
    with pytest.raises(ValidationError):
        Character.create(name="V", stats=_stats(), skills={"Fireball": 3})


def test_character_seriously_wounded_flag() -> None:
    """Core p. 186 RAW: SW triggers at HP *less than* 1/2 HP (round up), not at threshold."""
    char = Character.create(name="V", stats=_stats(BODY=6, WILL=6))  # HP 40, SW threshold 20
    assert not char.is_seriously_wounded
    char.current_hp = 21
    assert not char.is_seriously_wounded  # still Lightly Wounded
    char.current_hp = 20
    assert not char.is_seriously_wounded  # AT threshold — still Lightly Wounded
    char.current_hp = 19
    assert char.is_seriously_wounded  # below threshold — Seriously Wounded
    char.current_hp = 1
    assert char.is_seriously_wounded
    char.current_hp = 0  # Mortally Wounded — not SW
    assert not char.is_seriously_wounded


def test_character_cyberpsychosis_flag() -> None:
    char = Character.create(name="V", stats=_stats(EMP=5))
    assert not char.is_in_cyberpsychosis
    char.current_humanity = -1
    assert char.is_in_cyberpsychosis
    assert char.effective_emp == 0  # EMP zeroed in cyberpsychosis


def test_character_empty_name_rejected() -> None:
    with pytest.raises(ValidationError):
        Character.create(name="", stats=_stats())


def test_character_role_optional() -> None:
    # An NPC / generic character may have no Role
    char = Character.create(name="Random Mook", stats=_stats())
    assert char.role is None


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
