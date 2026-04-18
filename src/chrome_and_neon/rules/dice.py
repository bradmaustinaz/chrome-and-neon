"""Cyberpunk RED dice mechanic.

References (Core Rulebook v1.25, PDF page numbers in parentheses are book pages):
- Skill Check formula: STAT + Skill + 1d10 vs DV (p. 129)
- Critical Success: natural 10 explodes once (p. 130)
- Critical Failure: natural 1 fumbles once, subtract second d10 (p. 130)
- Opposed checks: tie goes to defender (p. 129)
- Difficulty Value table (p. 129)
"""

from __future__ import annotations

import random
from enum import IntEnum
from typing import Protocol

from pydantic import BaseModel, Field

__all__ = [
    "DV",
    "D10Roll",
    "Rng",
    "SkillCheck",
    "default_rng",
    "opposed",
    "roll_d6",
    "roll_d10",
    "skill_check",
]


class DV(IntEnum):
    """Difficulty Values for Skill Checks (Core Rulebook p. 129)."""

    SIMPLE = 9
    EVERYDAY = 13
    DIFFICULT = 15
    PROFESSIONAL = 17
    HEROIC = 21
    INCREDIBLE = 24
    LEGENDARY = 29


class Rng(Protocol):
    """Minimal RNG interface — random.Random satisfies this."""

    def randint(self, a: int, b: int) -> int: ...


# Module-level default RNG. Shared across rules modules so `rng=None` uses one
# deterministic stream per process. Tests should pass their own `Rng` argument.
default_rng: random.Random = random.Random()


class D10Roll(BaseModel):
    """Result of a single 1d10 roll with Cyberpunk RED crit/fumble mechanic."""

    natural: int = Field(ge=1, le=10, description="First d10 result.")
    explode: int | None = Field(
        default=None,
        description="Second d10 added on natural 10 (crit success). None otherwise.",
    )
    fumble: int | None = Field(
        default=None,
        description="Second d10 subtracted on natural 1 (crit failure). None otherwise.",
    )

    @property
    def total(self) -> int:
        """Net d10 contribution including crit explode or fumble subtraction."""
        if self.natural == 10 and self.explode is not None:
            return self.natural + self.explode
        if self.natural == 1 and self.fumble is not None:
            return self.natural - self.fumble
        return self.natural

    @property
    def is_crit_success(self) -> bool:
        return self.natural == 10

    @property
    def is_crit_failure(self) -> bool:
        return self.natural == 1


def roll_d10(rng: Rng | None = None) -> D10Roll:
    """Roll 1d10 with CP RED crit/fumble.

    Natural 10 triggers a single explode (another d10 added).
    Natural 1 triggers a single fumble (another d10 subtracted).
    A second natural 10/1 does NOT re-trigger the mechanic (Core p. 130).
    """
    r: Rng = rng if rng is not None else default_rng
    natural = r.randint(1, 10)
    explode = r.randint(1, 10) if natural == 10 else None
    fumble = r.randint(1, 10) if natural == 1 else None
    return D10Roll(natural=natural, explode=explode, fumble=fumble)


def roll_d6(rng: Rng | None = None) -> int:
    """Roll 1d6. No special mechanic — used for damage and similar."""
    r: Rng = rng if rng is not None else default_rng
    return r.randint(1, 6)


class SkillCheck(BaseModel):
    """A resolved Skill Check (Core p. 129).

    Total = stat + skill_level + modifier + roll.total.
    Success is determined against a DV (static) or another SkillCheck (opposed).
    """

    stat: int = Field(ge=0, description="STAT value (typically 1-8, can go higher).")
    skill_level: int = Field(
        ge=0, description="Skill Level, 0 if the character lacks the skill entirely."
    )
    modifier: int = Field(
        default=0,
        description="Sum of Modifiers: gear, cyberware, LUCK spent, conditions, etc.",
    )
    roll: D10Roll
    dv: int | None = Field(
        default=None,
        description="Target DV for static checks. None for opposed checks.",
    )

    @property
    def total(self) -> int:
        return self.stat + self.skill_level + self.modifier + self.roll.total

    @property
    def succeeded(self) -> bool | None:
        """True/False if compared against a DV; None for opposed checks (use opposed())."""
        if self.dv is None:
            return None
        return self.total >= self.dv


def skill_check(
    *,
    stat: int,
    skill_level: int = 0,
    modifier: int = 0,
    dv: int | None = None,
    rng: Rng | None = None,
) -> SkillCheck:
    """Make a Skill Check: roll 1d10 and build the result."""
    return SkillCheck(
        stat=stat,
        skill_level=skill_level,
        modifier=modifier,
        roll=roll_d10(rng),
        dv=dv,
    )


def opposed(attacker: SkillCheck, defender: SkillCheck) -> bool:
    """Resolve an opposed Skill Check. Returns True if attacker wins.

    Per Core p. 129: on a tie, the defender wins.
    """
    return attacker.total > defender.total
