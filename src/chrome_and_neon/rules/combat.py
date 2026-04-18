"""Cyberpunk RED combat mechanics.

Implements the deterministic combat math: initiative, damage application,
armor/ablation, Critical Injuries, Wound States, Death Saves.

All functions are pure — they return structured results. The orchestrator
or higher-level code is responsible for persisting state changes.

References (Core Rulebook v1.25, + Errata v1.25 where noted):
- Initiative = REF + 1d10, ties re-rolled: p. 168
- Turn = 1 Move Action + 1 Action: p. 168
- Move = MOVE * 2 m/yds: p. 169
- Ranged attacks, damage dice: p. 170-174
- Aimed Shot (-8, 1 ROF only; Head damage x2): p. 170
- Melee ignores half armor (round up): p. 175
- Armor & ablation (-1 SP per hit that causes HP damage): p. 185-186
- Errata p. 186: ablation only on armor penetration WITH HP damage.
- Wound States (Lightly/Seriously/Mortally Wounded): p. 186
- Critical Injuries (2+ sixes on damage, 5 bonus HP damage): p. 187
- Crit Injury tables: p. 187 (body), p. 188 (head)
- Death Save (d10 < BODY, nat 10 auto-fail): p. 188
"""

from __future__ import annotations

from enum import StrEnum
from math import ceil

from pydantic import BaseModel, Field

from chrome_and_neon.rules import dice
from chrome_and_neon.rules.character import Stats
from chrome_and_neon.rules.dice import D10Roll, Rng, default_rng

__all__ = [
    "BODY_CRIT_TABLE",
    "CRITS_INCREASING_DEATH_SAVE_PENALTY",
    "HEAD_CRIT_TABLE",
    "AttackType",
    "CritInjury",
    "DamageApplication",
    "DamageRoll",
    "DeathSaveResult",
    "HitLocation",
    "WoundState",
    "apply_damage",
    "compute_wound_state",
    "roll_critical_injury",
    "roll_damage",
    "roll_death_save",
    "roll_initiative",
    "wound_penalty",
]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AttackType(StrEnum):
    RANGED = "ranged"
    MELEE = "melee"


class HitLocation(StrEnum):
    """Where a hit lands. Body is the default; Head only via Aimed Shot to head."""

    BODY = "body"
    HEAD = "head"


class WoundState(StrEnum):
    """Wound States per Core p. 186. Each replaces the prior state's penalties."""

    HEALTHY = "healthy"
    LIGHTLY_WOUNDED = "lightly_wounded"
    SERIOUSLY_WOUNDED = "seriously_wounded"
    MORTALLY_WOUNDED = "mortally_wounded"
    DEAD = "dead"


class CritInjury(StrEnum):
    """Named Critical Injuries from Core p. 187-188."""

    # Body table (Core p. 187)
    DISMEMBERED_ARM = "Dismembered Arm"
    DISMEMBERED_HAND = "Dismembered Hand"
    COLLAPSED_LUNG = "Collapsed Lung"
    BROKEN_RIBS = "Broken Ribs"
    BROKEN_ARM = "Broken Arm"
    FOREIGN_OBJECT_BODY = "Foreign Object (Body)"
    BROKEN_LEG = "Broken Leg"
    TORN_MUSCLE = "Torn Muscle"
    SPINAL_INJURY = "Spinal Injury"
    CRUSHED_FINGERS = "Crushed Fingers"
    DISMEMBERED_LEG = "Dismembered Leg"
    # Head table (Core p. 188)
    LOST_EYE = "Lost Eye"
    BRAIN_INJURY = "Brain Injury"
    DAMAGED_EYE = "Damaged Eye"
    CONCUSSION = "Concussion"
    BROKEN_JAW = "Broken Jaw"
    FOREIGN_OBJECT_HEAD = "Foreign Object (Head)"
    WHIPLASH = "Whiplash"
    CRACKED_SKULL = "Cracked Skull"
    DAMAGED_EAR = "Damaged Ear"
    CRUSHED_WINDPIPE = "Crushed Windpipe"
    LOST_EAR = "Lost Ear"


# ---------------------------------------------------------------------------
# Crit tables
# ---------------------------------------------------------------------------


BODY_CRIT_TABLE: dict[int, CritInjury] = {
    2: CritInjury.DISMEMBERED_ARM,
    3: CritInjury.DISMEMBERED_HAND,
    4: CritInjury.COLLAPSED_LUNG,
    5: CritInjury.BROKEN_RIBS,
    6: CritInjury.BROKEN_ARM,
    7: CritInjury.FOREIGN_OBJECT_BODY,
    8: CritInjury.BROKEN_LEG,
    9: CritInjury.TORN_MUSCLE,
    10: CritInjury.SPINAL_INJURY,
    11: CritInjury.CRUSHED_FINGERS,
    12: CritInjury.DISMEMBERED_LEG,
}


HEAD_CRIT_TABLE: dict[int, CritInjury] = {
    2: CritInjury.LOST_EYE,
    3: CritInjury.BRAIN_INJURY,
    4: CritInjury.DAMAGED_EYE,
    5: CritInjury.CONCUSSION,
    6: CritInjury.BROKEN_JAW,
    7: CritInjury.FOREIGN_OBJECT_HEAD,
    8: CritInjury.WHIPLASH,
    9: CritInjury.CRACKED_SKULL,
    10: CritInjury.DAMAGED_EAR,
    11: CritInjury.CRUSHED_WINDPIPE,
    12: CritInjury.LOST_EAR,
}


# Injuries whose "Injury Effect" (Core p. 187-188) includes
# "Base Death Save Penalty is increased by 1."
CRITS_INCREASING_DEATH_SAVE_PENALTY: frozenset[CritInjury] = frozenset(
    {
        # Body
        CritInjury.DISMEMBERED_ARM,
        CritInjury.DISMEMBERED_HAND,
        CritInjury.COLLAPSED_LUNG,
        CritInjury.SPINAL_INJURY,
        CritInjury.DISMEMBERED_LEG,
        # Head
        CritInjury.LOST_EYE,
        CritInjury.BRAIN_INJURY,
        CritInjury.WHIPLASH,
        CritInjury.CRACKED_SKULL,
        CritInjury.CRUSHED_WINDPIPE,
        CritInjury.LOST_EAR,
    }
)


# ---------------------------------------------------------------------------
# Wound State
# ---------------------------------------------------------------------------


def compute_wound_state(
    *,
    current_hp: int,
    max_hp: int,
    dead: bool = False,
) -> WoundState:
    """Resolve Wound State from HP and dead flag (Core p. 186).

    Lightly Wounded: HP less than full.
    Seriously Wounded: HP less than 1/2 HP rounded up (strict RAW reading).
    Mortally Wounded: HP less than 1 (i.e., 0 or below).
    Dead: one failed Death Save (passed in as `dead=True`).
    """
    if dead:
        return WoundState.DEAD
    if current_hp < 1:
        return WoundState.MORTALLY_WOUNDED
    sw_threshold = ceil(max_hp / 2)
    if current_hp < sw_threshold:
        return WoundState.SERIOUSLY_WOUNDED
    if current_hp < max_hp:
        return WoundState.LIGHTLY_WOUNDED
    return WoundState.HEALTHY


def wound_penalty(state: WoundState) -> tuple[int, int]:
    """Return (action_penalty, move_penalty) for a Wound State (Core p. 186).

    Action penalty is the modifier to Check results from the wound.
    Move penalty is the modifier to MOVE m/yds available per Move Action.
    """
    if state == WoundState.SERIOUSLY_WOUNDED:
        return (-2, 0)
    if state == WoundState.MORTALLY_WOUNDED:
        return (-4, -6)
    return (0, 0)


# ---------------------------------------------------------------------------
# Initiative
# ---------------------------------------------------------------------------


def roll_initiative(stats: Stats, rng: Rng | None = None) -> tuple[int, D10Roll]:
    """Initiative = REF + 1d10 (Core p. 168). Returns (total, the d10 roll).

    Ties are resolved by re-rolling (book rule); callers handle the tie-break.
    The returned D10Roll carries the full crit/fumble mechanic even though the
    book doesn't explicitly call it out for initiative — treating initiative as
    a generic d10 matches how most tables play.
    """
    r = dice.roll_d10(rng)
    return stats.REF + r.total, r


# ---------------------------------------------------------------------------
# Damage
# ---------------------------------------------------------------------------


class DamageRoll(BaseModel):
    """Individual d6 rolls for a weapon damage roll (e.g., 2d6, 3d6, 5d6).

    Critical Injury trigger: 2+ dice showing 6 (Core p. 187).
    """

    dice_rolled: list[int] = Field(min_length=1)

    @property
    def total(self) -> int:
        return sum(self.dice_rolled)

    @property
    def sixes(self) -> int:
        return sum(1 for d in self.dice_rolled if d == 6)

    @property
    def is_critical(self) -> bool:
        return self.sixes >= 2


def roll_damage(num_dice: int, rng: Rng | None = None) -> DamageRoll:
    """Roll Nd6 for CP RED weapon damage."""
    if num_dice < 1:
        raise ValueError(f"num_dice must be >= 1, got {num_dice}")
    rolls = [dice.roll_d6(rng) for _ in range(num_dice)]
    return DamageRoll(dice_rolled=rolls)


class DamageApplication(BaseModel):
    """Result of applying a damage roll to armor + HP (Core p. 186).

    The caller reduces the defender's HP by `total_hp_damage` and ablates
    armor at the relevant location by `armor_ablated`.
    """

    raw_damage: int
    armor_sp_before: int
    effective_sp: int  # armor after melee halving, if applicable
    damage_through: int  # dmg to HP from the weapon roll (post-armor, pre-crit-bonus)
    armor_ablated: int  # 1 if armor absorbed any damage AND HP damage occurred
    critical_injury_triggered: bool
    crit_bonus_damage: int  # 5 if crit (Core p. 187); bypasses armor

    @property
    def total_hp_damage(self) -> int:
        return self.damage_through + self.crit_bonus_damage


def apply_damage(
    *,
    damage_roll: DamageRoll,
    attack_type: AttackType,
    armor_sp: int,
    hit_location: HitLocation = HitLocation.BODY,
) -> DamageApplication:
    """Compute damage application against armor (Core p. 186; Errata p. 186).

    Rules implemented:
    - Raw damage = sum of d6.
    - Melee halves SP (round up): Core p. 175 example ("SP11 treated as SP6").
    - Damage through = max(0, raw - effective SP).
    - Aimed Shot to head: damage-through is multiplied by 2 (Core p. 170).
      The caller supplies `hit_location=HEAD` to signal this.
    - Ablation: -1 SP at the location if armor absorbed any damage AND HP damage
      occurred (Errata p. 186 — "Ablation only occurs if the armor is penetrated
      and the target takes damage to their HP").
    - Critical Injury: 2+ sixes on damage dice (Core p. 187). Adds 5 HP damage
      that bypasses armor entirely; the injury itself is rolled separately via
      `roll_critical_injury`.
    """
    raw = damage_roll.total
    effective_sp = ceil(armor_sp / 2) if attack_type == AttackType.MELEE else armor_sp
    damage_through = max(0, raw - effective_sp)
    if hit_location == HitLocation.HEAD:
        damage_through *= 2
    # Errata p. 186: ablation requires BOTH armor penetrated AND HP damage taken.
    # Equivalently: damage got through AND armor had any SP to lose.
    # (0 SP means nothing to ablate; full absorption means no HP damage, no ablation.)
    armor_ablated = 1 if damage_through > 0 and effective_sp > 0 else 0
    crit = damage_roll.is_critical
    return DamageApplication(
        raw_damage=raw,
        armor_sp_before=armor_sp,
        effective_sp=effective_sp,
        damage_through=damage_through,
        armor_ablated=armor_ablated,
        critical_injury_triggered=crit,
        crit_bonus_damage=5 if crit else 0,
    )


# ---------------------------------------------------------------------------
# Critical Injuries
# ---------------------------------------------------------------------------


def roll_critical_injury(
    *,
    head: bool = False,
    existing_injuries: set[CritInjury] | None = None,
    rng: Rng | None = None,
    max_rerolls: int = 50,
) -> CritInjury:
    """Roll 2d6 on the Body or Head Critical Injury table (Core p. 187).

    Re-rolls if the rolled injury is already suffered by the target.
    If `max_rerolls` is exhausted (e.g., all 11 injuries present on the
    table already), returns the last rolled injury as a fallback.
    """
    existing = existing_injuries or set()
    table = HEAD_CRIT_TABLE if head else BODY_CRIT_TABLE
    injury = table[2]  # placeholder; overwritten in loop
    for _ in range(max_rerolls):
        total = dice.roll_d6(rng) + dice.roll_d6(rng)
        injury = table[total]
        if injury not in existing:
            return injury
    return injury


# ---------------------------------------------------------------------------
# Death Saves
# ---------------------------------------------------------------------------


class DeathSaveResult(BaseModel):
    """Result of a single Death Save (Core p. 188)."""

    roll: int = Field(ge=1, le=10)
    body: int
    penalty: int
    survived: bool


def roll_death_save(
    *,
    body: int,
    penalty: int = 0,
    rng: Rng | None = None,
) -> DeathSaveResult:
    """Roll a Death Save (Core p. 188).

    Survive iff (roll + penalty) < BODY. Natural 10 is an automatic failure
    regardless of BODY or penalty.

    Callers should track and increment the penalty for each subsequent Death
    Save this wound cycle, resetting it when the character is stabilized to
    1 HP — except that nasty Critical Injuries can raise the character's
    Base Death Save Penalty permanently (see CRITS_INCREASING_DEATH_SAVE_PENALTY).
    """
    r = rng if rng is not None else default_rng
    roll = r.randint(1, 10)
    # Nat 10 is an automatic fail regardless of BODY or penalty.
    survived = False if roll == 10 else (roll + penalty) < body
    return DeathSaveResult(
        roll=roll,
        body=body,
        penalty=penalty,
        survived=survived,
    )
