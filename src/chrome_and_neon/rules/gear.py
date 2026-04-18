"""Cyberpunk RED gear: weapons, armor, cyberware.

This module defines the immutable definitions from the Core Rulebook.
Mutable per-character instance state (current ammo, ablated SP, installed
cyberware) lives on the Character / orchestrator — these are templates only.

References (Core Rulebook v1.25, + Errata v1.25 where noted):
- Ranged weapon table: p. 171-172
  (Errata p. 95: Air Pistol is a Medium Pistol, not Very Heavy — Exotic weapon, not yet in M1.)
- Melee weapon table: p. 175
- Armor table: p. 185
- Cyberware chapter: p. 107-120 (full catalog p. 358+ deferred to M8)
- Humanity Loss at char gen vs post-gen: p. 111
- Price categories: p. 385
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

__all__ = [
    "ARMOR",
    "CYBERWARE_SAMPLE",
    "MELEE_WEAPONS",
    "RANGED_WEAPONS",
    "AltFireMode",
    "AmmoType",
    "ArmorDef",
    "ArmorLocation",
    "CyberwareDef",
    "CyberwareType",
    "InstallLevel",
    "PriceCategory",
    "WeaponDef",
    "WeaponType",
]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class PriceCategory(StrEnum):
    """Price brackets from Core p. 385."""

    CHEAP = "Cheap"  # 10eb
    EVERYDAY = "Everyday"  # 20eb
    COSTLY = "Costly"  # 50eb
    PREMIUM = "Premium"  # 100eb
    EXPENSIVE = "Expensive"  # 500eb
    VERY_EXPENSIVE = "V. Expensive"  # 1,000eb
    LUXURY = "Luxury"  # 5,000eb
    SUPER_LUXURY = "Super Luxury"  # 10,000eb+


class WeaponType(StrEnum):
    """Weapon classifications from Core p. 171 (ranged) and p. 175 (melee)."""

    MEDIUM_PISTOL = "Medium Pistol"
    HEAVY_PISTOL = "Heavy Pistol"
    VERY_HEAVY_PISTOL = "Very Heavy Pistol"
    SMG = "SMG"
    HEAVY_SMG = "Heavy SMG"
    SHOTGUN = "Shotgun"
    ASSAULT_RIFLE = "Assault Rifle"
    SNIPER_RIFLE = "Sniper Rifle"
    BOW_OR_CROSSBOW = "Bow or Crossbow"
    GRENADE_LAUNCHER = "Grenade Launcher"
    ROCKET_LAUNCHER = "Rocket Launcher"
    LIGHT_MELEE = "Light Melee Weapon"
    MEDIUM_MELEE = "Medium Melee Weapon"
    HEAVY_MELEE = "Heavy Melee Weapon"
    VERY_HEAVY_MELEE = "Very Heavy Melee Weapon"


class AmmoType(StrEnum):
    """Ammunition types from Core p. 171-172."""

    MEDIUM_PISTOL = "M Pistol"
    HEAVY_PISTOL = "H Pistol"
    VERY_HEAVY_PISTOL = "VH Pistol"
    SLUG = "Slug"
    RIFLE = "Rifle"
    ARROW = "Arrow"
    GRENADE = "Grenade"
    ROCKET = "Rocket"


class AltFireMode(StrEnum):
    """Alternate fire modes and special features (Core p. 173-174)."""

    AUTOFIRE = "Autofire"
    SUPPRESSIVE_FIRE = "Suppressive Fire"
    SHOTGUN_SHELL = "Shotgun Shell"
    EXPLOSIVE = "Explosive"


class ArmorLocation(StrEnum):
    """Armor slots (Core p. 185)."""

    HEAD = "head"
    BODY = "body"


class CyberwareType(StrEnum):
    """Cyberware categories (Core p. 110)."""

    FASHIONWARE = "Fashionware"
    NEURALWARE = "Neuralware"
    CYBEROPTICS = "Cyberoptics"
    CYBERAUDIO = "Cyberaudio"
    INTERNAL_BODY = "Internal Body"
    EXTERNAL_BODY = "External Body"
    CYBERLIMBS = "Cyberlimbs"
    BORGWARE = "Borgware"


class InstallLevel(StrEnum):
    """Where cyberware can be installed (Core p. 110)."""

    NOT_APPLICABLE = "N/A"
    MALL = "Mall"
    CLINIC = "Clinic"
    HOSPITAL = "Hospital"


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


class WeaponDef(BaseModel):
    """Immutable weapon template from the Core Rulebook tables.

    CP RED weapon damage is always Nd6, captured by `damage_dice`.
    """

    name: str
    weapon_type: WeaponType
    weapon_skill: str = Field(description="Canonical skill name from SKILL_REGISTRY.")
    damage_dice: int = Field(ge=1, description="N in NdN (all d6 in CP RED).")
    rate_of_fire: int = Field(ge=1, le=2)
    hands_required: int = Field(ge=1, le=2)
    concealable: bool
    cost_eb: int = Field(ge=0)
    price_category: PriceCategory
    is_melee: bool = False

    # Ranged-only
    magazine_size: int | None = Field(
        default=None, description="None for melee and bows (bows reload as part of attack)."
    )
    ammo_type: AmmoType | None = None
    alt_fire_modes: list[AltFireMode] = Field(default_factory=list)
    autofire_max: int | None = Field(
        default=None,
        description="Autofire damage multiplier cap: SMG=3, Assault Rifle=4 (Core p. 173).",
    )


class ArmorDef(BaseModel):
    """Immutable armor template from Core p. 185."""

    name: str
    sp: int = Field(ge=0, description="Base Stopping Power.")
    penalty: int = Field(le=0, description="REF/DEX/MOVE penalty while worn (non-positive).")
    cost_eb: int = Field(ge=0)
    price_category: PriceCategory


class CyberwareDef(BaseModel):
    """Immutable cyberware template (Core p. 111)."""

    name: str
    cw_type: CyberwareType
    install: InstallLevel
    description: str
    cost_eb: int = Field(ge=0)
    price_category: PriceCategory
    # Humanity Loss (Core p. 111): at Character Generation, the preset value is used
    # directly; post-generation it's rolled from the dice expression in parentheses.
    humanity_loss_preset: int = Field(ge=0)
    humanity_loss_dice: str | None = Field(
        default=None,
        description="Dice expression for post-gen HL, e.g. '2d6', '1d6', '1d6/2 Round up'.",
    )
    requires: list[str] = Field(
        default_factory=list,
        description="Names of prerequisite cyberware (e.g. Kerenzikov requires Neural Link).",
    )
    option_slots: int = Field(
        default=0,
        description="Slots this piece provides (foundational cyberware). 0 for options.",
    )
    slots_consumed: int = Field(default=1, description="Slots this piece consumes when installed.")


# ---------------------------------------------------------------------------
# Ranged weapon registry (Core p. 171-172)
# ---------------------------------------------------------------------------


def _ranged(
    name: str,
    weapon_type: WeaponType,
    weapon_skill: str,
    damage_dice: int,
    magazine_size: int,
    ammo_type: AmmoType,
    rate_of_fire: int,
    hands_required: int,
    concealable: bool,
    cost_eb: int,
    price_category: PriceCategory,
    alt_fire_modes: list[AltFireMode] | None = None,
    autofire_max: int | None = None,
) -> WeaponDef:
    return WeaponDef(
        name=name,
        weapon_type=weapon_type,
        weapon_skill=weapon_skill,
        damage_dice=damage_dice,
        magazine_size=magazine_size,
        ammo_type=ammo_type,
        rate_of_fire=rate_of_fire,
        hands_required=hands_required,
        concealable=concealable,
        cost_eb=cost_eb,
        price_category=price_category,
        alt_fire_modes=alt_fire_modes or [],
        autofire_max=autofire_max,
        is_melee=False,
    )


RANGED_WEAPONS: dict[str, WeaponDef] = {
    "Medium Pistol": _ranged(
        name="Medium Pistol",
        weapon_type=WeaponType.MEDIUM_PISTOL,
        weapon_skill="Handgun",
        damage_dice=2,
        magazine_size=12,
        ammo_type=AmmoType.MEDIUM_PISTOL,
        rate_of_fire=2,
        hands_required=1,
        concealable=True,
        cost_eb=50,
        price_category=PriceCategory.COSTLY,
    ),
    "Heavy Pistol": _ranged(
        name="Heavy Pistol",
        weapon_type=WeaponType.HEAVY_PISTOL,
        weapon_skill="Handgun",
        damage_dice=3,
        magazine_size=8,
        ammo_type=AmmoType.HEAVY_PISTOL,
        rate_of_fire=2,
        hands_required=1,
        concealable=True,
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
    ),
    "Very Heavy Pistol": _ranged(
        name="Very Heavy Pistol",
        weapon_type=WeaponType.VERY_HEAVY_PISTOL,
        weapon_skill="Handgun",
        damage_dice=4,
        magazine_size=8,
        ammo_type=AmmoType.VERY_HEAVY_PISTOL,
        rate_of_fire=1,
        hands_required=1,
        concealable=False,
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
    ),
    "SMG": _ranged(
        name="SMG",
        weapon_type=WeaponType.SMG,
        weapon_skill="Handgun",
        damage_dice=2,
        magazine_size=30,
        ammo_type=AmmoType.MEDIUM_PISTOL,
        rate_of_fire=1,
        hands_required=1,
        concealable=True,
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
        alt_fire_modes=[AltFireMode.AUTOFIRE, AltFireMode.SUPPRESSIVE_FIRE],
        autofire_max=3,
    ),
    "Heavy SMG": _ranged(
        name="Heavy SMG",
        weapon_type=WeaponType.HEAVY_SMG,
        weapon_skill="Handgun",
        damage_dice=3,
        magazine_size=40,
        ammo_type=AmmoType.HEAVY_PISTOL,
        rate_of_fire=1,
        hands_required=1,
        concealable=False,
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
        alt_fire_modes=[AltFireMode.AUTOFIRE, AltFireMode.SUPPRESSIVE_FIRE],
        autofire_max=3,
    ),
    "Shotgun": _ranged(
        name="Shotgun",
        weapon_type=WeaponType.SHOTGUN,
        weapon_skill="Shoulder Arms",
        damage_dice=5,
        magazine_size=4,
        ammo_type=AmmoType.SLUG,
        rate_of_fire=1,
        hands_required=2,
        concealable=False,
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        alt_fire_modes=[AltFireMode.SHOTGUN_SHELL],
    ),
    "Assault Rifle": _ranged(
        name="Assault Rifle",
        weapon_type=WeaponType.ASSAULT_RIFLE,
        weapon_skill="Shoulder Arms",
        damage_dice=5,
        magazine_size=25,
        ammo_type=AmmoType.RIFLE,
        rate_of_fire=1,
        hands_required=2,
        concealable=False,
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        alt_fire_modes=[AltFireMode.AUTOFIRE, AltFireMode.SUPPRESSIVE_FIRE],
        autofire_max=4,
    ),
    "Sniper Rifle": _ranged(
        name="Sniper Rifle",
        weapon_type=WeaponType.SNIPER_RIFLE,
        weapon_skill="Shoulder Arms",
        damage_dice=5,
        magazine_size=4,
        ammo_type=AmmoType.RIFLE,
        rate_of_fire=1,
        hands_required=2,
        concealable=False,
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
    ),
    "Bow or Crossbow": _ranged(
        name="Bow or Crossbow",
        weapon_type=WeaponType.BOW_OR_CROSSBOW,
        weapon_skill="Archery",
        damage_dice=4,
        magazine_size=1,  # loaded per shot
        ammo_type=AmmoType.ARROW,
        rate_of_fire=1,
        hands_required=2,
        concealable=False,
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
    ),
    "Grenade Launcher": _ranged(
        name="Grenade Launcher",
        weapon_type=WeaponType.GRENADE_LAUNCHER,
        weapon_skill="Heavy Weapons",
        damage_dice=6,
        magazine_size=2,
        ammo_type=AmmoType.GRENADE,
        rate_of_fire=1,
        hands_required=2,
        concealable=False,
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        alt_fire_modes=[AltFireMode.EXPLOSIVE],
    ),
    "Rocket Launcher": _ranged(
        name="Rocket Launcher",
        weapon_type=WeaponType.ROCKET_LAUNCHER,
        weapon_skill="Heavy Weapons",
        damage_dice=8,
        magazine_size=1,
        ammo_type=AmmoType.ROCKET,
        rate_of_fire=1,
        hands_required=2,
        concealable=False,
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        alt_fire_modes=[AltFireMode.EXPLOSIVE],
    ),
}


# ---------------------------------------------------------------------------
# Melee weapon registry (Core p. 175)
# ---------------------------------------------------------------------------


def _melee(
    name: str,
    weapon_type: WeaponType,
    damage_dice: int,
    rate_of_fire: int,
    concealable: bool,
    cost_eb: int,
    price_category: PriceCategory,
) -> WeaponDef:
    return WeaponDef(
        name=name,
        weapon_type=weapon_type,
        weapon_skill="Melee Weapon",
        damage_dice=damage_dice,
        rate_of_fire=rate_of_fire,
        hands_required=1,
        concealable=concealable,
        cost_eb=cost_eb,
        price_category=price_category,
        is_melee=True,
    )


MELEE_WEAPONS: dict[str, WeaponDef] = {
    "Light Melee Weapon": _melee(
        name="Light Melee Weapon",
        weapon_type=WeaponType.LIGHT_MELEE,
        damage_dice=1,
        rate_of_fire=2,
        concealable=True,
        cost_eb=50,
        price_category=PriceCategory.COSTLY,
    ),
    "Medium Melee Weapon": _melee(
        name="Medium Melee Weapon",
        weapon_type=WeaponType.MEDIUM_MELEE,
        damage_dice=2,
        rate_of_fire=2,
        concealable=False,
        cost_eb=50,
        price_category=PriceCategory.COSTLY,
    ),
    "Heavy Melee Weapon": _melee(
        name="Heavy Melee Weapon",
        weapon_type=WeaponType.HEAVY_MELEE,
        damage_dice=3,
        rate_of_fire=2,
        concealable=False,
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
    ),
    "Very Heavy Melee Weapon": _melee(
        name="Very Heavy Melee Weapon",
        weapon_type=WeaponType.VERY_HEAVY_MELEE,
        damage_dice=4,
        rate_of_fire=1,
        concealable=False,
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
    ),
}


# ---------------------------------------------------------------------------
# Armor registry (Core p. 185)
# ---------------------------------------------------------------------------


def _armor(
    name: str,
    sp: int,
    penalty: int,
    cost_eb: int,
    price_category: PriceCategory,
) -> ArmorDef:
    return ArmorDef(
        name=name, sp=sp, penalty=penalty, cost_eb=cost_eb, price_category=price_category
    )


ARMOR: dict[str, ArmorDef] = {
    "Leathers": _armor(
        "Leathers", sp=4, penalty=0, cost_eb=20, price_category=PriceCategory.EVERYDAY
    ),
    "Kevlar": _armor("Kevlar", sp=7, penalty=0, cost_eb=50, price_category=PriceCategory.COSTLY),
    "Light Armorjack": _armor(
        "Light Armorjack", sp=11, penalty=0, cost_eb=100, price_category=PriceCategory.PREMIUM
    ),
    "Bodyweight Suit": _armor(
        "Bodyweight Suit",
        sp=11,
        penalty=0,
        cost_eb=1000,
        price_category=PriceCategory.VERY_EXPENSIVE,
    ),
    "Medium Armorjack": _armor(
        "Medium Armorjack", sp=12, penalty=-2, cost_eb=100, price_category=PriceCategory.PREMIUM
    ),
    "Heavy Armorjack": _armor(
        "Heavy Armorjack", sp=13, penalty=-2, cost_eb=500, price_category=PriceCategory.EXPENSIVE
    ),
    "Flak": _armor("Flak", sp=15, penalty=-4, cost_eb=500, price_category=PriceCategory.EXPENSIVE),
    "Metalgear": _armor(
        "Metalgear", sp=18, penalty=-4, cost_eb=5000, price_category=PriceCategory.LUXURY
    ),
}


# ---------------------------------------------------------------------------
# Cyberware sample (Core p. 111+)
#
# This is a REPRESENTATIVE sample, enough to exercise the data model and seed
# common combat-relevant cyberware. The full catalog (Core p. 358+) lands in
# milestone M8 (Netrunning + Role abilities).
# ---------------------------------------------------------------------------


CYBERWARE_SAMPLE: dict[str, CyberwareDef] = {
    "Biomonitor": CyberwareDef(
        name="Biomonitor",
        cw_type=CyberwareType.FASHIONWARE,
        install=InstallLevel.MALL,
        description="Subdermal implant generating a vitals readout; can link to Agent.",
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
        humanity_loss_preset=0,
        humanity_loss_dice=None,
    ),
    "Neural Link": CyberwareDef(
        name="Neural Link",
        cw_type=CyberwareType.NEURALWARE,
        install=InstallLevel.CLINIC,
        description="Wired artificial nervous system. Required to use Neuralware.",
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        humanity_loss_preset=7,
        humanity_loss_dice="2d6",
        option_slots=5,
    ),
    "Kerenzikov": CyberwareDef(
        name="Kerenzikov",
        cw_type=CyberwareType.NEURALWARE,
        install=InstallLevel.CLINIC,
        description="Speedware. +2 to Initiative. Only one Speedware at a time.",
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        humanity_loss_preset=14,
        humanity_loss_dice="4d6",
        requires=["Neural Link"],
    ),
    "Sandevistan": CyberwareDef(
        name="Sandevistan",
        cw_type=CyberwareType.NEURALWARE,
        install=InstallLevel.CLINIC,
        description=(
            "Speedware. Activated as an Action: +3 Initiative for 1 minute, 1 hour cooldown. "
            "Only one Speedware at a time."
        ),
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        humanity_loss_preset=7,
        humanity_loss_dice="2d6",
        requires=["Neural Link"],
    ),
    "Pain Editor": CyberwareDef(
        name="Pain Editor",
        cw_type=CyberwareType.NEURALWARE,
        install=InstallLevel.NOT_APPLICABLE,
        description="Chipware. User ignores Seriously Wounded penalties.",
        cost_eb=1000,
        price_category=PriceCategory.VERY_EXPENSIVE,
        humanity_loss_preset=14,
        humanity_loss_dice="4d6",
        requires=["Chipware Socket"],
    ),
    "Cybereye": CyberwareDef(
        name="Cybereye",
        cw_type=CyberwareType.CYBEROPTICS,
        install=InstallLevel.CLINIC,
        description="Artificial eye. Has 3 Option Slots. Some options require paired eyes.",
        cost_eb=100,
        price_category=PriceCategory.PREMIUM,
        humanity_loss_preset=7,
        humanity_loss_dice="2d6",
        option_slots=3,
    ),
    "Image Enhance": CyberwareDef(
        name="Image Enhance",
        cw_type=CyberwareType.CYBEROPTICS,
        install=InstallLevel.MALL,
        description=(
            "+2 to Perception, Lip Reading, and Conceal/Reveal Object. "
            "Requires two Cybereyes (paired)."
        ),
        cost_eb=500,
        price_category=PriceCategory.EXPENSIVE,
        humanity_loss_preset=3,
        humanity_loss_dice="1d6",
        requires=["Cybereye"],
    ),
    "Grafted Muscle and Bone Lace": CyberwareDef(
        # Errata p. 114, p. 363: +2 BODY, stacks, cap BODY 10.
        name="Grafted Muscle and Bone Lace",
        cw_type=CyberwareType.INTERNAL_BODY,
        install=InstallLevel.HOSPITAL,
        description=(
            "Increases BODY by 2 (affects HP, Wound Threshold, Death Save). "
            "Multiple installations stack. Cannot raise BODY above 10."
        ),
        cost_eb=1000,
        price_category=PriceCategory.VERY_EXPENSIVE,
        humanity_loss_preset=14,
        humanity_loss_dice="4d6",
    ),
}
