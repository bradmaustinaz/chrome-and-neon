"""Tests for chrome_and_neon.rules.gear.

Page references are Core Rulebook v1.25 (+ Errata v1.25 where noted).
"""

from __future__ import annotations

import pytest

from chrome_and_neon.rules.gear import (
    ARMOR,
    CYBERWARE_SAMPLE,
    MELEE_WEAPONS,
    RANGED_WEAPONS,
    AltFireMode,
    AmmoType,
    ArmorDef,
    CyberwareType,
    InstallLevel,
    PriceCategory,
    WeaponType,
)

# ---------------------------------------------------------------------------
# Ranged weapons (Core p. 171-172)
# ---------------------------------------------------------------------------


def test_all_eleven_ranged_weapons_present() -> None:
    expected = {
        "Medium Pistol",
        "Heavy Pistol",
        "Very Heavy Pistol",
        "SMG",
        "Heavy SMG",
        "Shotgun",
        "Assault Rifle",
        "Sniper Rifle",
        "Bow or Crossbow",
        "Grenade Launcher",
        "Rocket Launcher",
    }
    assert set(RANGED_WEAPONS.keys()) == expected


@pytest.mark.parametrize(
    ("weapon_name", "damage_dice", "magazine", "rof", "hands", "concealable"),
    [
        # Direct transcription of Core p. 171-172 weapon table.
        ("Medium Pistol", 2, 12, 2, 1, True),
        ("Heavy Pistol", 3, 8, 2, 1, True),
        ("Very Heavy Pistol", 4, 8, 1, 1, False),
        ("SMG", 2, 30, 1, 1, True),
        ("Heavy SMG", 3, 40, 1, 1, False),
        ("Shotgun", 5, 4, 1, 2, False),
        ("Assault Rifle", 5, 25, 1, 2, False),
        ("Sniper Rifle", 5, 4, 1, 2, False),
        ("Bow or Crossbow", 4, 1, 1, 2, False),
        ("Grenade Launcher", 6, 2, 1, 2, False),
        ("Rocket Launcher", 8, 1, 1, 2, False),
    ],
)
def test_ranged_weapon_stats_match_book(
    weapon_name: str,
    damage_dice: int,
    magazine: int,
    rof: int,
    hands: int,
    concealable: bool,
) -> None:
    w = RANGED_WEAPONS[weapon_name]
    assert w.damage_dice == damage_dice
    assert w.magazine_size == magazine
    assert w.rate_of_fire == rof
    assert w.hands_required == hands
    assert w.concealable == concealable
    assert not w.is_melee


def test_autofire_weapons_have_correct_caps() -> None:
    """Autofire multiplier cap: SMG/Heavy SMG=3, Assault Rifle=4 (Core p. 173)."""
    assert RANGED_WEAPONS["SMG"].autofire_max == 3
    assert RANGED_WEAPONS["Heavy SMG"].autofire_max == 3
    assert RANGED_WEAPONS["Assault Rifle"].autofire_max == 4
    assert RANGED_WEAPONS["Sniper Rifle"].autofire_max is None


def test_autofire_weapons_have_autofire_mode() -> None:
    for name in ("SMG", "Heavy SMG", "Assault Rifle"):
        assert AltFireMode.AUTOFIRE in RANGED_WEAPONS[name].alt_fire_modes
        assert AltFireMode.SUPPRESSIVE_FIRE in RANGED_WEAPONS[name].alt_fire_modes


def test_shotgun_has_shell_mode() -> None:
    assert AltFireMode.SHOTGUN_SHELL in RANGED_WEAPONS["Shotgun"].alt_fire_modes


def test_explosive_weapons_have_explosive_mode() -> None:
    for name in ("Grenade Launcher", "Rocket Launcher"):
        assert AltFireMode.EXPLOSIVE in RANGED_WEAPONS[name].alt_fire_modes


def test_ranged_weapons_use_correct_skill() -> None:
    skill_map = {
        "Medium Pistol": "Handgun",
        "Heavy Pistol": "Handgun",
        "Very Heavy Pistol": "Handgun",
        "SMG": "Handgun",
        "Heavy SMG": "Handgun",
        "Shotgun": "Shoulder Arms",
        "Assault Rifle": "Shoulder Arms",
        "Sniper Rifle": "Shoulder Arms",
        "Bow or Crossbow": "Archery",
        "Grenade Launcher": "Heavy Weapons",
        "Rocket Launcher": "Heavy Weapons",
    }
    for name, skill in skill_map.items():
        assert RANGED_WEAPONS[name].weapon_skill == skill


def test_ranged_ammo_types() -> None:
    assert RANGED_WEAPONS["Medium Pistol"].ammo_type == AmmoType.MEDIUM_PISTOL
    assert RANGED_WEAPONS["SMG"].ammo_type == AmmoType.MEDIUM_PISTOL  # SMG uses M Pistol
    assert RANGED_WEAPONS["Heavy SMG"].ammo_type == AmmoType.HEAVY_PISTOL
    assert RANGED_WEAPONS["Shotgun"].ammo_type == AmmoType.SLUG
    assert RANGED_WEAPONS["Bow or Crossbow"].ammo_type == AmmoType.ARROW


# ---------------------------------------------------------------------------
# Melee weapons (Core p. 175)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("weapon_name", "damage_dice", "rof", "concealable", "price"),
    [
        ("Light Melee Weapon", 1, 2, True, PriceCategory.COSTLY),
        ("Medium Melee Weapon", 2, 2, False, PriceCategory.COSTLY),
        ("Heavy Melee Weapon", 3, 2, False, PriceCategory.PREMIUM),
        ("Very Heavy Melee Weapon", 4, 1, False, PriceCategory.EXPENSIVE),
    ],
)
def test_melee_weapon_stats_match_book(
    weapon_name: str,
    damage_dice: int,
    rof: int,
    concealable: bool,
    price: PriceCategory,
) -> None:
    w = MELEE_WEAPONS[weapon_name]
    assert w.damage_dice == damage_dice
    assert w.rate_of_fire == rof
    assert w.concealable == concealable
    assert w.price_category == price
    assert w.is_melee
    assert w.weapon_skill == "Melee Weapon"
    assert w.ammo_type is None
    assert w.magazine_size is None


def test_four_melee_weapon_classes() -> None:
    assert len(MELEE_WEAPONS) == 4


# ---------------------------------------------------------------------------
# Armor (Core p. 185)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("armor_name", "sp", "penalty", "cost_eb", "price"),
    [
        # Direct transcription of Core p. 185 armor table.
        ("Leathers", 4, 0, 20, PriceCategory.EVERYDAY),
        ("Kevlar", 7, 0, 50, PriceCategory.COSTLY),
        ("Light Armorjack", 11, 0, 100, PriceCategory.PREMIUM),
        ("Bodyweight Suit", 11, 0, 1000, PriceCategory.VERY_EXPENSIVE),
        ("Medium Armorjack", 12, -2, 100, PriceCategory.PREMIUM),
        ("Heavy Armorjack", 13, -2, 500, PriceCategory.EXPENSIVE),
        ("Flak", 15, -4, 500, PriceCategory.EXPENSIVE),
        ("Metalgear", 18, -4, 5000, PriceCategory.LUXURY),
    ],
)
def test_armor_stats_match_book(
    armor_name: str, sp: int, penalty: int, cost_eb: int, price: PriceCategory
) -> None:
    a = ARMOR[armor_name]
    assert a.sp == sp
    assert a.penalty == penalty
    assert a.cost_eb == cost_eb
    assert a.price_category == price


def test_armor_penalty_never_positive() -> None:
    for a in ARMOR.values():
        assert a.penalty <= 0


def test_armor_sp_ascending_by_tier_roughly() -> None:
    """Sanity check: heavier armor has higher SP."""
    assert ARMOR["Leathers"].sp < ARMOR["Kevlar"].sp < ARMOR["Light Armorjack"].sp
    assert ARMOR["Medium Armorjack"].sp < ARMOR["Heavy Armorjack"].sp
    assert ARMOR["Heavy Armorjack"].sp < ARMOR["Flak"].sp < ARMOR["Metalgear"].sp


def test_armor_def_rejects_positive_penalty() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ArmorDef(
            name="NotArmor",
            sp=5,
            penalty=2,
            cost_eb=100,
            price_category=PriceCategory.PREMIUM,
        )


# ---------------------------------------------------------------------------
# Cyberware (Core p. 110-120)
# ---------------------------------------------------------------------------


def test_cyberware_sample_populated() -> None:
    assert len(CYBERWARE_SAMPLE) >= 5


def test_cyberware_types_all_enumerated() -> None:
    """All 8 CyberwareType categories exist (Core p. 110)."""
    assert len(list(CyberwareType)) == 8


def test_install_levels_all_enumerated() -> None:
    """Install levels: N/A + Mall + Clinic + Hospital (Core p. 110)."""
    assert {il.value for il in InstallLevel} == {"N/A", "Mall", "Clinic", "Hospital"}


def test_neural_link_is_foundational_with_five_slots() -> None:
    """Neural Link is Neuralware's foundational piece with 5 Option Slots (Core p. 112)."""
    nl = CYBERWARE_SAMPLE["Neural Link"]
    assert nl.cw_type == CyberwareType.NEURALWARE
    assert nl.option_slots == 5
    assert nl.humanity_loss_preset == 7
    assert nl.humanity_loss_dice == "2d6"


def test_kerenzikov_requires_neural_link() -> None:
    """Speedware requires Neural Link (Core p. 112)."""
    k = CYBERWARE_SAMPLE["Kerenzikov"]
    assert "Neural Link" in k.requires
    assert k.humanity_loss_preset == 14
    assert k.humanity_loss_dice == "4d6"


def test_grafted_muscle_bone_lace_errata_text() -> None:
    """Errata p. 114, p. 363: Grafted Muscle and Bone Lace stacks, cap BODY 10."""
    g = CYBERWARE_SAMPLE["Grafted Muscle and Bone Lace"]
    assert "stack" in g.description.lower()
    assert "10" in g.description


def test_biomonitor_is_fashionware_no_humanity_loss() -> None:
    b = CYBERWARE_SAMPLE["Biomonitor"]
    assert b.cw_type == CyberwareType.FASHIONWARE
    assert b.humanity_loss_preset == 0
    assert b.humanity_loss_dice is None


# ---------------------------------------------------------------------------
# Enum completeness
# ---------------------------------------------------------------------------


def test_all_weapon_types_used_by_registry() -> None:
    """Every WeaponType is used by at least one registered weapon."""
    all_weapons = list(RANGED_WEAPONS.values()) + list(MELEE_WEAPONS.values())
    used_types = {w.weapon_type for w in all_weapons}
    assert used_types == set(WeaponType)


def test_price_categories_cover_eight_tiers() -> None:
    """Eight price brackets (Core p. 385)."""
    assert len(list(PriceCategory)) == 8
