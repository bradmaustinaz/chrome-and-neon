"""Validator agent — silent referee for DM/NPC output.

Emits `Pass` or `Fail(category, reason, citation?)` given the DM's narration,
the scene it narrates into, the player's last input, and retrieved rules
chunks (M5 canon sources). The orchestrator consumes the verdict and drives
retry on fail.

For M5 the validator checks four rule types:
- meta_break
- invented_outcome
- rule_contradiction   (citation required)
- scene_contradiction

`malformed` is reserved for the orchestrator to synthesize when the DM's own
output can't be parsed — the validator never emits it.

Tasks 7-8 add the `ValidatorAgent` class, `parse_response`, `build_messages`,
and the system prompt. Task 6 is types only.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from chrome_and_neon.rag.query import Citation

__all__ = [
    "Fail",
    "Pass",
    "RejectionCategory",
    "ValidatorRequest",
    "ValidatorResponse",
]


class RejectionCategory(StrEnum):
    META_BREAK = "meta_break"
    INVENTED_OUTCOME = "invented_outcome"
    RULE_CONTRADICTION = "rule_contradiction"
    SCENE_CONTRADICTION = "scene_contradiction"
    MALFORMED = "malformed"


class Pass(BaseModel):
    kind: Literal["pass"] = "pass"


class Fail(BaseModel):
    kind: Literal["fail"] = "fail"
    category: RejectionCategory
    reason: str = Field(min_length=1)
    citation: Citation | None = None


class ValidatorResponse(BaseModel):
    verdict: Pass | Fail = Field(discriminator="kind")


class ValidatorRequest(BaseModel):
    scene_description: str
    player_input: str | None
    dm_narration: str
    rag_context: list[Citation]
