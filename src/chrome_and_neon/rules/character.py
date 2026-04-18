"""Cyberpunk RED character data model.

References (Core Rulebook v1.25, + Errata v1.25 where noted):
- The ten Primary STATs (INT/REF/DEX/TECH/COOL/WILL/LUCK/MOVE/BODY/EMP): Core p. 72
- Stat ranges 2-8 for starting characters: Core p. 78
- HP = 10 + 5 * ceil((BODY + WILL) / 2): Core p. 79
- Seriously Wounded Threshold = ceil(HP / 2): Core p. 79
- Death Save = BODY: Core p. 79
- Max Humanity = 10 * EMP: Core p. 80
- EMP derived from Humanity (tens place): Core p. 80
- Nine Skill Categories: Core p. 81
- Ten Roles: Core p. 29
- Skill List: Core p. 130-141
- ERRATA p. 452: all Control Skills use REF (not TECH)
"""

from __future__ import annotations

from enum import StrEnum
from math import ceil
from typing import NamedTuple

from pydantic import BaseModel, Field, computed_field, field_validator

__all__ = [
    "MULTI_INSTANCE_SKILLS",
    "SKILL_REGISTRY",
    "Character",
    "Role",
    "SkillCategory",
    "SkillDef",
    "Stat",
    "Stats",
    "derive_death_save",
    "derive_max_hp",
    "derive_max_humanity",
    "derive_seriously_wounded_threshold",
    "humanity_to_emp",
]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Stat(StrEnum):
    """The ten Primary STATs (Core p. 72)."""

    INT = "INT"
    REF = "REF"
    DEX = "DEX"
    TECH = "TECH"
    COOL = "COOL"
    WILL = "WILL"
    LUCK = "LUCK"
    MOVE = "MOVE"
    BODY = "BODY"
    EMP = "EMP"


class SkillCategory(StrEnum):
    """The nine Skill Categories (Core p. 81)."""

    AWARENESS = "Awareness"
    BODY = "Body"
    CONTROL = "Control"
    EDUCATION = "Education"
    FIGHTING = "Fighting"
    PERFORMANCE = "Performance"
    RANGED_WEAPON = "Ranged Weapon"
    SOCIAL = "Social"
    TECHNIQUE = "Technique"


class Role(StrEnum):
    """The ten Roles (Core p. 29). Role abilities are implemented in roles.py (M8)."""

    ROCKERBOY = "Rockerboy"
    SOLO = "Solo"
    NETRUNNER = "Netrunner"
    TECH = "Tech"
    MEDTECH = "Medtech"
    MEDIA = "Media"
    EXEC = "Exec"
    LAWMAN = "Lawman"
    FIXER = "Fixer"
    NOMAD = "Nomad"


# ---------------------------------------------------------------------------
# Skill registry
# ---------------------------------------------------------------------------


class SkillDef(NamedTuple):
    """Canonical skill definition from Core p. 130-141 (post-errata)."""

    name: str
    category: SkillCategory
    stat: Stat
    double_cost: bool = False


def _s(name: str, category: SkillCategory, stat: Stat, *, double_cost: bool = False) -> SkillDef:
    return SkillDef(name=name, category=category, stat=stat, double_cost=double_cost)


SKILL_REGISTRY: dict[str, SkillDef] = {
    # Awareness
    "Concentration": _s("Concentration", SkillCategory.AWARENESS, Stat.WILL),
    "Conceal/Reveal Object": _s("Conceal/Reveal Object", SkillCategory.AWARENESS, Stat.INT),
    "Lip Reading": _s("Lip Reading", SkillCategory.AWARENESS, Stat.INT),
    "Perception": _s("Perception", SkillCategory.AWARENESS, Stat.INT),
    "Tracking": _s("Tracking", SkillCategory.AWARENESS, Stat.INT),
    # Body
    "Athletics": _s("Athletics", SkillCategory.BODY, Stat.DEX),
    "Contortionist": _s("Contortionist", SkillCategory.BODY, Stat.DEX),
    "Dance": _s("Dance", SkillCategory.BODY, Stat.DEX),
    "Endurance": _s("Endurance", SkillCategory.BODY, Stat.WILL),
    "Resist Torture/Drugs": _s("Resist Torture/Drugs", SkillCategory.BODY, Stat.WILL),
    "Stealth": _s("Stealth", SkillCategory.BODY, Stat.DEX),
    # Control (ERRATA p. 452: all REF)
    "Drive Land Vehicle": _s("Drive Land Vehicle", SkillCategory.CONTROL, Stat.REF),
    "Pilot Air Vehicle": _s("Pilot Air Vehicle", SkillCategory.CONTROL, Stat.REF, double_cost=True),
    "Pilot Sea Vehicle": _s("Pilot Sea Vehicle", SkillCategory.CONTROL, Stat.REF),
    "Riding": _s("Riding", SkillCategory.CONTROL, Stat.REF),
    # Education
    "Accounting": _s("Accounting", SkillCategory.EDUCATION, Stat.INT),
    "Animal Handling": _s("Animal Handling", SkillCategory.EDUCATION, Stat.INT),
    "Bureaucracy": _s("Bureaucracy", SkillCategory.EDUCATION, Stat.INT),
    "Business": _s("Business", SkillCategory.EDUCATION, Stat.INT),
    "Composition": _s("Composition", SkillCategory.EDUCATION, Stat.INT),
    "Criminology": _s("Criminology", SkillCategory.EDUCATION, Stat.INT),
    "Cryptography": _s("Cryptography", SkillCategory.EDUCATION, Stat.INT),
    "Deduction": _s("Deduction", SkillCategory.EDUCATION, Stat.INT),
    "Education": _s("Education", SkillCategory.EDUCATION, Stat.INT),
    "Gamble": _s("Gamble", SkillCategory.EDUCATION, Stat.INT),
    "Language": _s("Language", SkillCategory.EDUCATION, Stat.INT),
    "Library Search": _s("Library Search", SkillCategory.EDUCATION, Stat.INT),
    "Local Expert": _s("Local Expert", SkillCategory.EDUCATION, Stat.INT),
    "Science": _s("Science", SkillCategory.EDUCATION, Stat.INT),
    "Tactics": _s("Tactics", SkillCategory.EDUCATION, Stat.INT),
    "Wilderness Survival": _s("Wilderness Survival", SkillCategory.EDUCATION, Stat.INT),
    # Fighting
    "Brawling": _s("Brawling", SkillCategory.FIGHTING, Stat.DEX),
    "Evasion": _s("Evasion", SkillCategory.FIGHTING, Stat.DEX),
    "Martial Arts": _s("Martial Arts", SkillCategory.FIGHTING, Stat.DEX, double_cost=True),
    "Melee Weapon": _s("Melee Weapon", SkillCategory.FIGHTING, Stat.DEX),
    # Performance
    "Acting": _s("Acting", SkillCategory.PERFORMANCE, Stat.COOL),
    "Play Instrument": _s("Play Instrument", SkillCategory.PERFORMANCE, Stat.TECH),
    # Ranged Weapon
    "Archery": _s("Archery", SkillCategory.RANGED_WEAPON, Stat.REF),
    "Autofire": _s("Autofire", SkillCategory.RANGED_WEAPON, Stat.REF, double_cost=True),
    "Handgun": _s("Handgun", SkillCategory.RANGED_WEAPON, Stat.REF),
    "Heavy Weapons": _s("Heavy Weapons", SkillCategory.RANGED_WEAPON, Stat.REF, double_cost=True),
    "Shoulder Arms": _s("Shoulder Arms", SkillCategory.RANGED_WEAPON, Stat.REF),
    # Social
    "Bribery": _s("Bribery", SkillCategory.SOCIAL, Stat.COOL),
    "Conversation": _s("Conversation", SkillCategory.SOCIAL, Stat.EMP),
    "Human Perception": _s("Human Perception", SkillCategory.SOCIAL, Stat.EMP),
    "Interrogation": _s("Interrogation", SkillCategory.SOCIAL, Stat.COOL),
    "Persuasion": _s("Persuasion", SkillCategory.SOCIAL, Stat.COOL),
    "Personal Grooming": _s("Personal Grooming", SkillCategory.SOCIAL, Stat.COOL),
    "Streetwise": _s("Streetwise", SkillCategory.SOCIAL, Stat.COOL),
    "Trading": _s("Trading", SkillCategory.SOCIAL, Stat.COOL),
    "Wardrobe & Style": _s("Wardrobe & Style", SkillCategory.SOCIAL, Stat.COOL),
    # Technique
    "Air Vehicle Tech": _s("Air Vehicle Tech", SkillCategory.TECHNIQUE, Stat.TECH),
    "Basic Tech": _s("Basic Tech", SkillCategory.TECHNIQUE, Stat.TECH),
    "Cybertech": _s("Cybertech", SkillCategory.TECHNIQUE, Stat.TECH),
    "Demolitions": _s("Demolitions", SkillCategory.TECHNIQUE, Stat.TECH, double_cost=True),
    "Electronics/Security Tech": _s(
        "Electronics/Security Tech", SkillCategory.TECHNIQUE, Stat.TECH, double_cost=True
    ),
    "First Aid": _s("First Aid", SkillCategory.TECHNIQUE, Stat.TECH),
    "Forgery": _s("Forgery", SkillCategory.TECHNIQUE, Stat.TECH),
    "Land Vehicle Tech": _s("Land Vehicle Tech", SkillCategory.TECHNIQUE, Stat.TECH),
    "Paint/Draw/Sculpt": _s("Paint/Draw/Sculpt", SkillCategory.TECHNIQUE, Stat.TECH),
    "Paramedic": _s("Paramedic", SkillCategory.TECHNIQUE, Stat.TECH, double_cost=True),
    "Photography/Film": _s("Photography/Film", SkillCategory.TECHNIQUE, Stat.TECH),
    "Pick Lock": _s("Pick Lock", SkillCategory.TECHNIQUE, Stat.TECH),
    "Pick Pocket": _s("Pick Pocket", SkillCategory.TECHNIQUE, Stat.TECH),
    "Sea Vehicle Tech": _s("Sea Vehicle Tech", SkillCategory.TECHNIQUE, Stat.TECH),
    "Weaponstech": _s("Weaponstech", SkillCategory.TECHNIQUE, Stat.TECH),
}

# Skills that are taken as specific instances (Language: X, Local Expert: Y). Core p. 131-135.
MULTI_INSTANCE_SKILLS: set[str] = {"Language", "Local Expert"}


# ---------------------------------------------------------------------------
# Derived-stat functions
# ---------------------------------------------------------------------------


class Stats(BaseModel):
    """The ten Primary STATs. Starting PCs are 2-8 per STAT; NPCs can go lower/higher."""

    INT: int = Field(ge=0)
    REF: int = Field(ge=0)
    DEX: int = Field(ge=0)
    TECH: int = Field(ge=0)
    COOL: int = Field(ge=0)
    WILL: int = Field(ge=0)
    LUCK: int = Field(ge=0)
    MOVE: int = Field(ge=0)
    BODY: int = Field(ge=0)
    EMP: int = Field(ge=0)

    def for_stat(self, s: Stat) -> int:
        return int(getattr(self, s.value))


def derive_max_hp(stats: Stats) -> int:
    """HP = 10 + 5 * ceil((BODY + WILL) / 2). Core p. 79."""
    return 10 + 5 * ceil((stats.BODY + stats.WILL) / 2)


def derive_seriously_wounded_threshold(max_hp: int) -> int:
    """Half of Max HP, rounded up. Core p. 79."""
    return ceil(max_hp / 2)


def derive_death_save(stats: Stats) -> int:
    """Death Save target = BODY. Core p. 79."""
    return stats.BODY


def derive_max_humanity(stats: Stats) -> int:
    """Max Humanity = 10 * EMP. Core p. 80."""
    return 10 * stats.EMP


def humanity_to_emp(current_humanity: int) -> int:
    """Current EMP = Humanity // 10 (Core p. 80: tens place of Humanity = EMP).

    Humanity 44 -> EMP 4; Humanity 39 -> EMP 3; Humanity 0 -> EMP 0.
    Negative Humanity (cyberpsychosis) also yields EMP 0.
    """
    if current_humanity <= 0:
        return 0
    return current_humanity // 10


# ---------------------------------------------------------------------------
# Character model
# ---------------------------------------------------------------------------


def _canonical_skill_name(skill_key: str) -> str:
    """Strip specialization suffix ('Language: Streetslang' -> 'Language')."""
    return skill_key.split(":", 1)[0].strip()


class Character(BaseModel):
    """A Cyberpunk RED character (PC or NPC).

    `skills` maps either a canonical skill name or a multi-instance key
    like "Language: Streetslang" to the Skill Level (0-10 typical).

    Use `Character.create(...)` to initialize current_hp / current_humanity
    to their derived maxima.
    """

    name: str = Field(min_length=1)
    role: Role | None = None
    stats: Stats
    skills: dict[str, int] = Field(default_factory=dict)
    current_hp: int = Field(ge=0)
    current_humanity: int

    @field_validator("skills")
    @classmethod
    def _validate_skill_keys(cls, v: dict[str, int]) -> dict[str, int]:
        for key, level in v.items():
            canonical = _canonical_skill_name(key)
            if canonical not in SKILL_REGISTRY:
                raise ValueError(f"Unknown skill: {canonical!r}")
            if canonical not in MULTI_INSTANCE_SKILLS and ":" in key:
                raise ValueError(
                    f"Skill {canonical!r} is not multi-instance; drop the ':' specialization"
                )
            if level < 0:
                raise ValueError(f"Skill level for {key!r} must be >= 0 (got {level})")
        return v

    # Derived stats ---------------------------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_hp(self) -> int:
        return derive_max_hp(self.stats)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def seriously_wounded_threshold(self) -> int:
        return derive_seriously_wounded_threshold(self.max_hp)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def death_save(self) -> int:
        return derive_death_save(self.stats)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_humanity(self) -> int:
        return derive_max_humanity(self.stats)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def effective_emp(self) -> int:
        """EMP derived from current Humanity (Core p. 80)."""
        return humanity_to_emp(self.current_humanity)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_seriously_wounded(self) -> bool:
        """Seriously Wounded when HP < threshold (Core p. 186: 'Less than 1/2 HP').

        Note: at HP exactly equal to the threshold you are still Lightly Wounded.
        This is a common point of table confusion — RAW is strict less-than.
        """
        return 0 < self.current_hp < self.seriously_wounded_threshold

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_in_cyberpsychosis(self) -> bool:
        """Humanity below 0 triggers cyberpsychosis. Core p. 80."""
        return self.current_humanity < 0

    # Lookups ---------------------------------------------------------------

    def skill_level(self, skill_key: str) -> int:
        """Return the Character's level in the given skill (0 if untrained)."""
        canonical = _canonical_skill_name(skill_key)
        if canonical not in SKILL_REGISTRY:
            raise ValueError(f"Unknown skill: {canonical!r}")
        return self.skills.get(skill_key, 0)

    def skill_base(self, skill_key: str) -> int:
        """STAT + Skill Level (Core p. 81). 0 skill for untrained."""
        canonical = _canonical_skill_name(skill_key)
        sdef = SKILL_REGISTRY.get(canonical)
        if sdef is None:
            raise ValueError(f"Unknown skill: {canonical!r}")
        return self.stats.for_stat(sdef.stat) + self.skills.get(skill_key, 0)

    # Construction helper ---------------------------------------------------

    @classmethod
    def create(
        cls,
        *,
        name: str,
        stats: Stats,
        role: Role | None = None,
        skills: dict[str, int] | None = None,
    ) -> Character:
        """Build a character with HP and Humanity at their derived maxima."""
        return cls(
            name=name,
            role=role,
            stats=stats,
            skills=skills or {},
            current_hp=derive_max_hp(stats),
            current_humanity=derive_max_humanity(stats),
        )
