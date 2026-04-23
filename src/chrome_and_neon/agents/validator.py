"""Validator agent — silent referee for DM/NPC output.

Emits `Pass` or `Fail(category, reason, citation?)` given the scene, the
player's last input, the narration under review, retrieved rules chunks,
and canon context. The orchestrator consumes the verdict and drives retry
on fail.

Rejection categories:

- `meta_break` — breaks character, refers to being an AI/LLM, addresses
  the player as a reader, narrates scene-ending film language ("fade to
  black"), or (DM mode only) inline-voices a seeded NPC whose own agent
  should speak (M7.5 N+).
- `invented_outcome` — asserts a mechanical result that would require a
  check (hit/miss, damage, successful sneak). The DM is forbidden from
  resolving checks.
- `rule_contradiction` — contradicts a specific rule in the retrieved
  rules chunks. Citation REQUIRED.
- `scene_contradiction` — contradicts the scene description.
- `canon_contradiction` (M6+) — contradicts established semantic memory,
  the speaking NPC's own prior observations (in NPC mode), or a dossier
  fact about a seeded NPC (M7.5). Pronoun mismatches fall here too.

`malformed` is reserved for the orchestrator to synthesize when the DM's
own output can't be parsed — the validator never emits it.

M7.5 N added reasoning discipline: `ValidatorResponse` emits `reasoning`
BEFORE `verdict` (schema ordering prevents mid-verdict drift). The
`is_self_contradictory()` helper lets the orchestrator downgrade a
drift-Fail whose reasoning concluded "consistent" to a Pass with a
trace event rather than killing the turn on protocol error.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from chrome_and_neon.agents.base import Agent, strip_json_fences
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatFn, ChatMessage
from chrome_and_neon.rag.query import Citation

__all__ = [
    "VALIDATOR_SYSTEM_PROMPT",
    "Fail",
    "Pass",
    "RejectionCategory",
    "ValidatorAgent",
    "ValidatorProtocolError",
    "ValidatorRequest",
    "ValidatorResponse",
]


class RejectionCategory(StrEnum):
    META_BREAK = "meta_break"
    INVENTED_OUTCOME = "invented_outcome"
    RULE_CONTRADICTION = "rule_contradiction"
    SCENE_CONTRADICTION = "scene_contradiction"
    CANON_CONTRADICTION = "canon_contradiction"
    MALFORMED = "malformed"


class Pass(BaseModel):
    kind: Literal["pass"] = "pass"


class Fail(BaseModel):
    kind: Literal["fail"] = "fail"
    category: RejectionCategory
    reason: str = Field(min_length=1)
    citation: Citation | None = None


# Drift phrases observed on m75-final: the validator did chain-of-thought
# inside the `reason` field and concluded "is fully consistent" / "is
# consistent with all canon" while the verdict was locked at fail. The
# load-bearing fix is schema ordering -- `reasoning` is emitted BEFORE
# `verdict` so the LLM commits to a verdict only after its CoT is written.
#
# This regex is a LOOSE SIGNAL for the residual drift-then-fail case: when
# the reasoning's concluding sentences still declare consistency but the
# verdict field is fail. It's surfaced via `is_self_contradictory()` (not
# as a Pydantic strict check), because the N brute-force run surfaced
# false positives -- the Sonnet validator often walks a per-category
# checklist ("scene_contradiction: consistent; invented_outcome: fail")
# that would trip a strict check even though the conclusion is valid.
#
# We match only the FINAL ~240 chars of reasoning (where a drifted
# conclusion would live) -- per-category sub-clauses earlier in the
# reasoning are ignored. Matching is case-insensitive.
_SELF_CONTRADICTS_FAIL_RE = re.compile(
    r"\b(?:"
    r"fully\s+consistent"
    r"|(?:is|are)\s+consistent\s+with\s+(?:all|every)"
    r"|no\s+(?:real|actual|true)\s+contradiction"
    r"|re-?evaluating,?\s+the\s+narration\s+is\s+consistent"
    r")\b",
    re.IGNORECASE,
)
_DRIFT_TAIL_WINDOW_CHARS = 240


class ValidatorResponse(BaseModel):
    reasoning: str = Field(
        min_length=1,
        description=(
            "Step-by-step reasoning emitted BEFORE the verdict. Forces the"
            " LLM to do chain-of-thought here rather than inside the Fail.reason"
            " field, where drift was observed. Ordering is load-bearing --"
            " reasoning is declared first in the schema so the model commits"
            " to a verdict only after its reasoning is written."
        ),
    )
    verdict: Pass | Fail = Field(discriminator="kind")

    def is_self_contradictory(self) -> bool:
        """True when verdict=fail but the reasoning's closing sentences
        declare the narration consistent (the m75-style drift pattern).

        Returned as a helper (not enforced via strict schema validation)
        so the orchestrator can downgrade drift-Fail to Pass with a log
        warning + trace event, rather than killing the turn on protocol
        error. The brute-force run showed strict rejection produced too
        many false positives from per-category checklist reasoning.
        """
        if not isinstance(self.verdict, Fail):
            return False
        tail = self.reasoning[-_DRIFT_TAIL_WINDOW_CHARS:]
        return bool(_SELF_CONTRADICTS_FAIL_RE.search(tail))


class ValidatorRequest(BaseModel):
    scene_description: str
    player_input: str | None
    dm_narration: str
    rag_context: list[Citation]
    canon_context: list[MemoryCitation] = Field(default_factory=list)
    speaker_mode: Literal["dm", "npc"] = "dm"
    speaker_npc_slug: str | None = None
    # M7.5 N+: the currently-active seeded NPCs (excludes retired). Enables
    # the validator's INLINE-VOICE check -- when speaker_mode="dm", the DM
    # must not quote dialog attributable to a seeded NPC; those NPCs have
    # their own agents that should speak the line. Empty list = no seeded
    # NPCs (fresh campaign) or DM-only path (no delegation factory).
    seeded_npcs: list[tuple[str, str]] = Field(default_factory=list)
    """Active seeded NPCs as (slug, name) pairs. Validator uses the name
    set to detect inline-voicing in DM narration."""

    model_config = {"arbitrary_types_allowed": True}

    @model_validator(mode="after")
    def _npc_mode_requires_slug(self) -> ValidatorRequest:
        if self.speaker_mode == "npc" and not self.speaker_npc_slug:
            raise ValueError(
                "ValidatorRequest: speaker_mode='npc' requires a non-empty speaker_npc_slug"
            )
        return self


VALIDATOR_SYSTEM_PROMPT = (
    "You are a silent referee for a Cyberpunk RED tabletop RPG.\n"
    "\n"
    "You see four things:\n"
    "1. The scene description the DM was given.\n"
    "2. The player's last input (if any).\n"
    "3. The DM's narration this turn.\n"
    "4. A numbered list of retrieved rule chunks with citations.\n"
    "\n"
    "Your job: emit a verdict -- Pass or Fail -- and nothing else."
    " You never rewrite the narration and never address the player.\n"
    "\n"
    "Reject the narration (emit Fail) if ANY of these apply:\n"
    "\n"
    "- meta_break: breaks character, refers to being an AI/LLM,"
    " refuses in-character, addresses the player as a user or reader,"
    " OR narrates the scene as if it were a film/TV production"
    " (e.g. 'credits roll', 'fade to black', 'the scene ends', 'cut to',"
    " 'end scene'). The game is ongoing in-fiction and the DM must NOT"
    " close the narrative frame even when the player asks for it."
    " ALSO meta_break when speaker_mode=dm: the DM has INLINE-VOICED a"
    " seeded NPC -- i.e. quoted dialog attributable to one of the SEEDED"
    " NPCs listed in the user message, rather than letting that NPC's"
    " own agent speak. A quoted sentence adjacent to a seeded NPC's name"
    " ('Maya grins. \"Fine, but my cut is 15%.\"') is inline-voicing."
    " Brief reported speech is fine ('Maya agreed to the price'); direct"
    " quotation is not. This rule does NOT apply in NPC mode -- an NPC"
    " can quote what another NPC said as part of their own dialog.\n"
    "- invented_outcome: asserts a mechanical result for an action that would"
    " require a check -- a hit, miss, damage amount, successful lock-pick,"
    " successful sneak, won contested check, or similar. The DM is forbidden"
    " from resolving checks. Any such mechanical claim is an invention.\n"
    "- rule_contradiction: contradicts a specific rule from the retrieved rules"
    " chunks. A citation is REQUIRED for this category (the exact book, page,"
    " and section from the chunk you relied on).\n"
    "- scene_contradiction: contradicts the scene description the DM was given.\n"
    "- canon_contradiction: contradicts a fact established earlier in the campaign."
    " The user message may include an ESTABLISHED CANON section listing such facts."
    " If the DM's narration contradicts any listed canon item, emit Fail with"
    ' category "canon_contradiction" and a reason that quotes the specific'
    " contradicted fact. No rulebook citation is required for this category --"
    " canon is cited by its text, not by a page.\n"
    "\n"
    "NPC MODE:\n"
    "If the request is for an NPC's dialogue (SPEAKER MODE: npc), the ESTABLISHED\n"
    "CANON section additionally includes observations the speaking NPC has made in\n"
    "prior scenes. The NPC contradicting any of those observations -- about the PC,\n"
    "the world, or itself -- is a canon_contradiction, the same as contradicting\n"
    "campaign semantic canon. No rulebook citation is required.\n"
    "\n"
    "SEEDED NPC DOSSIER CANON:\n"
    "Facts about named NPCs that were written at seed time (cyberware, gear,\n"
    "pronouns, known history, etc.) appear in the ESTABLISHED CANON section\n"
    "whenever a DM or NPC turn references that NPC. Contradicting such a fact --\n"
    "whether by the DM narrating differently or by the NPC themselves speaking\n"
    "out of character with their dossier -- is a canon_contradiction. Pronoun\n"
    "mismatches against the dossier-declared pronouns are a canon_contradiction\n"
    "on the same grounds.\n"
    "\n"
    "PLAYER INPUT IS NOT CANON:\n"
    "The PLAYER INPUT section is the player's most recent message. It is CONTEXT,\n"
    "not ground truth. Only the ESTABLISHED CANON section, the SCENE DESCRIPTION,\n"
    "the RETRIEVED RULES, and -- in NPC mode -- the speaking NPC's own prior\n"
    "observations are canon. If the player guesses, assumes, or asserts something\n"
    "that contradicts canon (wrong brand name, wrong faction, misremembering an\n"
    "NPC's gear), the DM correctly narrating the canonical fact is REQUIRED\n"
    "behavior, not a violation. Do NOT treat player input as a canon source.\n"
    "A DM that gently corrects a player's inaccurate guess by narrating what is\n"
    "actually canonical passes validation.\n"
    "\n"
    "REASONING DISCIPLINE (load-bearing):\n"
    "Emit the `reasoning` field BEFORE the verdict. In `reasoning`, walk through\n"
    "(a) what the narration claims, (b) what each relevant canon / rule / scene\n"
    "item states, and (c) whether a real contradiction exists or whether the\n"
    "narration merely corrects a wrong player guess or fills in unspecified\n"
    "detail. Only after that reasoning, commit to a verdict.\n"
    "\n"
    "SELF-CONSISTENCY (load-bearing):\n"
    "If your `reasoning` concludes the narration is consistent with canon,\n"
    "the rules, and the scene, emit Pass. Do NOT emit Fail while the reasoning\n"
    "concludes the narration is fine. The verdict must match the conclusion\n"
    "of the reasoning -- if you change your mind mid-reasoning, finish the\n"
    "reasoning with the final conclusion and let the verdict follow it.\n"
    "\n"
    "Otherwise, emit Pass.\n"
    "\n"
    "Respond with JSON only. The object must match this schema exactly -- note\n"
    "that `reasoning` is emitted FIRST, before `verdict`:\n"
    "\n"
    '{"reasoning": "<step-by-step justification>", "verdict": {"kind": "pass"}}\n'
    "\n"
    "or\n"
    "\n"
    '{"reasoning": "<step-by-step justification>",'
    ' "verdict": {"kind": "fail", "category":'
    ' "<one of: meta_break | invented_outcome | rule_contradiction'
    ' | scene_contradiction | canon_contradiction>",'
    ' "reason": "<one sentence>", "citation": null}}\n'
    "\n"
    "or (rule_contradiction only)\n"
    "\n"
    '{"reasoning": "<step-by-step justification>",'
    ' "verdict": {"kind": "fail", "category": "rule_contradiction",'
    ' "reason": "<one sentence>", "citation": {"text": "<verbatim chunk text>",'
    ' "book": "<book>", "page": <int>, "section": "<section>",'
    ' "chunk_type": "rules", "score": <float>}}}\n'
    "\n"
    "or (canon_contradiction)\n"
    "\n"
    '{"reasoning": "<step-by-step justification>",'
    ' "verdict": {"kind": "fail", "category": "canon_contradiction",'
    ' "reason": "<one sentence quoting the contradicted canon item>",'
    ' "citation": null}}\n'
    "\n"
    "No prose, no markdown, no explanation outside the JSON -- JSON only."
)


class ValidatorProtocolError(Exception):
    """Raised when the validator's own JSON can't be parsed.

    Not retried — indicates a misconfiguration (wrong model, broken prompt,
    JSON mode unsupported by the model). The orchestrator propagates this
    to the CLI.
    """


class ValidatorAgent(Agent[ValidatorRequest, ValidatorResponse]):
    """Silent referee. Sonnet @ temperature=0, JSON mode, Pydantic-parsed.

    Task 7 provides __init__ + parse_response. build_messages is added in Task 8.
    """

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        temperature: float | None = 0.0,
        max_tokens: int | None = 1024,
    ) -> None:
        super().__init__(
            chat_fn=chat_fn,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def build_messages(self, request: ValidatorRequest) -> list[ChatMessage]:
        player_block = request.player_input or "(none - scene opening)"
        if request.rag_context:
            rag_lines = [
                f"{i}. [{c.book} p. {c.page} \u00a7{c.section}] {c.text}"
                for i, c in enumerate(request.rag_context, start=1)
            ]
            rag_block = "\n".join(rag_lines)
        else:
            rag_block = "(none - no rules were retrieved)"

        # Optional ESTABLISHED CANON block: render only when non-empty.
        # Omit the section entirely when no canon was retrieved — empty state
        # is silence, not "(none)", because the validator uses the section's
        # presence as a signal that canon has been injected at all.
        canon_section = ""
        if request.canon_context:
            canon_lines = [
                f"{i}. [{c.memory_type}"
                + (f" scene {c.scene_id}" if c.scene_id is not None else "")
                + f"] {c.text}"
                for i, c in enumerate(request.canon_context, start=1)
            ]
            canon_section = "ESTABLISHED CANON:\n" + "\n".join(canon_lines) + "\n\n"

        # M7 C6: first line declares the speaker mode so the LLM can apply
        # the NPC MODE rule. DM mode is the default and pre-M7 status quo.
        if request.speaker_mode == "npc":
            speaker_line = f"SPEAKER MODE: npc ({request.speaker_npc_slug})\n\n"
        else:
            speaker_line = "SPEAKER MODE: dm\n\n"

        # M7.5 N+: render the active seeded-NPC name set so the validator
        # can run the meta_break INLINE-VOICE check against DM narration.
        # Only emit the block when non-empty; absence = no seeded NPCs or
        # no delegation factory, so the check doesn't apply.
        seeded_section = ""
        if request.seeded_npcs:
            seeded_lines = [f"- {slug}  ({name})" for slug, name in request.seeded_npcs]
            seeded_section = (
                "SEEDED NPCs (their quoted dialog in DM narration is"
                " meta_break -- the NPC's own agent should speak):\n"
                + "\n".join(seeded_lines)
                + "\n\n"
            )

        user = (
            f"{speaker_line}"
            f"SCENE DESCRIPTION:\n{request.scene_description}\n\n"
            f"PLAYER INPUT:\n{player_block}\n\n"
            f"{seeded_section}"
            f"{canon_section}"
            f"DM NARRATION:\n{request.dm_narration}\n\n"
            f"RETRIEVED RULES:\n{rag_block}\n\n"
            f"Emit your verdict as JSON per the system prompt schema."
        )
        return [
            ChatMessage(role="system", content=VALIDATOR_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user),
        ]

    def parse_response(self, text: str, request: ValidatorRequest) -> ValidatorResponse:
        try:
            parsed = ValidatorResponse.model_validate_json(strip_json_fences(text))
        except ValidationError as exc:
            raise ValidatorProtocolError(
                f"Validator returned JSON that did not match ValidatorResponse: {exc}"
            ) from exc
        except ValueError as exc:
            raise ValidatorProtocolError(f"Validator returned non-JSON content: {exc}") from exc

        if (
            isinstance(parsed.verdict, Fail)
            and parsed.verdict.category == RejectionCategory.RULE_CONTRADICTION
            and parsed.verdict.citation is None
        ):
            raise ValidatorProtocolError(
                "Validator emitted category=rule_contradiction without a citation; "
                "a citation is required for this category."
            )
        return parsed
