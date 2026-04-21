"""Summarizer agent -- scene transcript -> structured memory payloads.

Runs at scene-end (token threshold or explicit CLI command) to condense
the scene's turns into: one episodic scene summary + zero-or-more semantic
facts + zero-or-more NPC observations. The output is consumed by
`memory.writer.apply_summarizer_response`.

JSON mode + temperature 0.3 (from config/models.toml). The summarizer is
not on the rejection-retry loop like the DM -- a protocol error (wrong
JSON shape, etc.) is a misconfig and propagates.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from chrome_and_neon.agents.base import Agent, strip_json_fences
from chrome_and_neon.agents.dm import NpcSummary
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.memory.writer import NpcObservationInput, SemanticFactInput
from chrome_and_neon.openrouter import ChatFn, ChatMessage

__all__ = [
    "SUMMARIZER_SYSTEM_PROMPT",
    "SummarizerAgent",
    "SummarizerProtocolError",
    "SummarizerRequest",
    "SummarizerResponse",
    "TurnRecord",
]


class TurnRecord(BaseModel):
    """One turn's input+output pair, flattened for the summarizer prompt.

    The summarizer doesn't need the SQLModel `Turn` type -- just the
    conversational content. Using a plain Pydantic model keeps this
    module decoupled from state/.

    `speaker_npc_slug` (M7 F9): None = DM narration (pre-M7 default); a slug
    = this turn was an NPC's dialog. The prompt renders "Turn N (NPC <slug>):"
    when set so the summarizer attributes dialog correctly.
    """

    ordinal: int = Field(ge=1)
    player_input: str | None
    narration: str = Field(min_length=1)
    speaker_npc_slug: str | None = None


class SummarizerRequest(BaseModel):
    """Input to one summarizer invocation -- one scene's transcript."""

    scene_description: str = Field(min_length=1)
    session_ordinal_hint: int | None = None
    turns: list[TurnRecord] = Field(min_length=1)
    existing_fact_candidates: list[MemoryCitation] = Field(default_factory=list)
    # M7 follow-up: pass the campaign's seeded NPCs so the summarizer emits
    # `npc_observations.npc_id` values from this list only. Smoke test caught
    # the summarizer inferring slugs from display names (e.g. emitting
    # 'maya-luxembourg' for the seeded slug 'maya'). Empty list = pre-M7
    # behavior (no constraint; unknown slugs flow through).
    seeded_npcs: list[NpcSummary] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


class SummarizerResponse(BaseModel):
    """The structured payload emitted by one summarizer call."""

    episodic_summary: str = Field(min_length=1)
    semantic_facts: list[SemanticFactInput] = Field(default_factory=list)
    npc_observations: list[NpcObservationInput] = Field(default_factory=list)


SUMMARIZER_SYSTEM_PROMPT = (
    "You are the memory summarizer for a single-player Cyberpunk RED game.\n"
    "\n"
    "You run after a scene has played out and produce THREE outputs from one call:\n"
    "1. One `episodic_summary` -- a ~3-6 sentence prose summary of the scene\n"
    "   written in the narrative past tense. This is what the DM will retrieve\n"
    "   later to recall 'what happened in that scene'. Include who/where/what\n"
    "   and any concrete outcomes (who won a fight, what was taken, who died,\n"
    "   where the party now is).\n"
    "\n"
    "2. Zero or more `semantic_facts` -- single-sentence canonical facts about\n"
    "   the world or named entities that were established this scene. These\n"
    "   become campaign canon and the validator treats them as ground truth\n"
    "   in every future scene.\n"
    "\n"
    "   DEFAULT TO EMITTING ZERO. Canon is expensive: every semantic_fact\n"
    "   you write becomes a constraint on every future scene. Most scenes\n"
    "   should emit NO semantic_facts at all -- the episodic_summary alone\n"
    "   captures what happened.\n"
    "\n"
    "   THE ENDURING-FACT TEST (apply before every emission):\n"
    "   Ask yourself: 'Will this still be true in three months of play, in\n"
    "   a completely different scene, without any of the current context?'\n"
    "   Only emit the fact if the answer is an unambiguous YES.\n"
    "\n"
    "   PASS examples (timeless, subject-specific):\n"
    "   - 'Maya lost her right leg in the Old Combat Zone.' (permanent injury)\n"
    "   - 'Rex carries a Militech Arms Avenger handgun.' (owned gear)\n"
    "   - 'The Afterlife is Maya's fixer base in Watson.' (durable place+role)\n"
    "   - 'The Voodoo Boys operate out of Pacifica.' (faction territory)\n"
    "   - 'Zara defected from Arasaka to the Voodoo Boys.' (career arc fact)\n"
    "\n"
    "   FAIL examples (scene-local; DO NOT emit as semantic_facts --\n"
    "   they belong in `episodic_summary` instead):\n"
    "   - 'Zara was in a safehouse in Heywood at the time of this meeting.'\n"
    "     (scene-local location; NEXT scene they may be anywhere)\n"
    "   - 'Maya handed the PC a dossier.' (one-scene interaction)\n"
    "   - 'Rex nodded before speaking.' (gesture in one moment)\n"
    "   - 'The PC was wearing their jacket.' (ephemeral detail)\n"
    "   - 'Maya was skeptical of the PC this scene.' (mood this moment)\n"
    "\n"
    "   RED-FLAG PHRASES that indicate an ephemeral 'fact' (never emit one\n"
    "   containing these): 'at the time of this', 'during this meeting',\n"
    "   'during this scene', 'at this point', 'this moment', 'in this\n"
    "   encounter', 'just now', 'currently was', 'this evening'. If the\n"
    "   fact only makes sense tied to a specific occasion, it is NOT canon.\n"
    "\n"
    "   Each semantic fact has a `fact_category`, one of:\n"
    "   npc | location | faction | favor | event | item | other\n"
    "   (`event` is reserved for events that have DURABLE consequence --\n"
    "   'Rex lost his arm in the 4th Corp War' is an event_fact; 'Rex drew\n"
    "   his gun this scene' is NOT.)\n"
    "\n"
    "   Supersession: if the scene ESTABLISHED A FACT THAT CONTRADICTS an\n"
    "   `existing_fact_candidate` you were shown, set `supersedes_ids` to\n"
    "   the id handle(s) shown in brackets for the contradicted fact(s).\n"
    "   Only supersede on real contradictions -- 'Maya got a new arm' supersedes\n"
    "   'Maya has no left arm'; 'Maya went to the store' does NOT supersede\n"
    "   'Maya has no left arm'.\n"
    "\n"
    "3. Zero or more `npc_observations` -- per-NPC impressions of the PC or\n"
    "   world, from THAT NPC's point of view. `npc_id` is a stable slug\n"
    "   (lowercase, hyphens, ASCII). `observation_kind` is one of:\n"
    "   about_pc | about_world | about_self\n"
    "   Emit an observation only when a named NPC had a meaningful interaction\n"
    "   with the PC or formed an impression this scene.\n"
    "\n"
    "NPC-VOICED TURNS: lines prefixed with `Turn N (NPC <slug>):` are that NPC's\n"
    "own dialog (the DM delegated the line to them). Attribute such dialog to\n"
    "that NPC in your episodic summary, and consider it first-hand evidence\n"
    "when emitting `npc_observations` about that slug.\n"
    "\n"
    "SEEDED NPCs: the user message may include a SEEDED NPCs section listing the\n"
    "canonical slug, display name, and role of every named NPC in this campaign.\n"
    "When emitting `npc_observations.npc_id`, you MUST use one of those slugs\n"
    "verbatim -- do NOT invent a new slug from the display name. If a scene\n"
    "involves a named NPC not in the SEEDED NPCs list, do not emit an\n"
    "`npc_observation` for them (the observation will be dropped).\n"
    "\n"
    "Output JSON only, matching this schema exactly:\n"
    "\n"
    "{\n"
    '  "episodic_summary": "<prose paragraph>",\n'
    '  "semantic_facts": [\n'
    "    {\n"
    '      "fact_text": "<one sentence>",\n'
    '      "subject": "<noun phrase the fact is about>",\n'
    '      "fact_category":'
    ' "<one of: npc | location | faction | favor | event | item | other>",\n'
    '      "supersedes_ids": ["<id handle>"]  // empty array if nothing superseded\n'
    "    }\n"
    "  ],\n"
    '  "npc_observations": [\n'
    "    {\n"
    '      "npc_id": "<slug>",\n'
    '      "observation_text": "<what the NPC noticed>",\n'
    '      "observation_kind":'
    ' "<one of: about_pc | about_world | about_self>"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "\n"
    "No prose outside the JSON. No markdown fences. JSON only."
)


class SummarizerProtocolError(Exception):
    """Raised when the summarizer's own JSON can't be parsed.

    Not retried -- indicates a misconfiguration (wrong model, broken prompt,
    JSON mode unsupported by the model). The orchestrator propagates this
    to the CLI.
    """


class SummarizerAgent(Agent[SummarizerRequest, SummarizerResponse]):
    """Scene-summarizer. Sonnet @ temperature=0.3, JSON mode, Pydantic-parsed."""

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        temperature: float | None = 0.3,
        max_tokens: int | None = 2048,
    ) -> None:
        super().__init__(
            chat_fn=chat_fn,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def build_messages(self, request: SummarizerRequest) -> list[ChatMessage]:
        # Each candidate is rendered with its real `chroma_id` in brackets.
        # When the LLM emits `supersedes_ids`, it should quote those ids
        # verbatim. The orchestrator validates each quoted id against the
        # candidate set before applying the supersession -- hallucinated ids
        # are silently dropped.
        # M7 F9: label NPC-voiced turns as "Turn N (NPC <slug>):" so the
        # summarizer attributes dialog to the right NPC.
        turn_lines = [
            (
                f"Turn {t.ordinal} (NPC {t.speaker_npc_slug}):\n"
                if t.speaker_npc_slug is not None
                else f"Turn {t.ordinal}:\n"
            )
            + f"  Player: {t.player_input or '(scene opening -- no player input)'}\n"
            + f"  DM: {t.narration}"
            for t in request.turns
        ]
        turns_block = "\n\n".join(turn_lines)

        if request.existing_fact_candidates:
            cand_lines = [
                f"{i}. [id={c.chroma_id}] ({c.subject or '<no subject>'}) {c.text}"
                for i, c in enumerate(request.existing_fact_candidates, start=1)
            ]
            cand_block = "\n".join(cand_lines)
        else:
            cand_block = "(none -- no prior semantic facts were retrieved for this subject seed)"

        session_hint = (
            str(request.session_ordinal_hint)
            if request.session_ordinal_hint is not None
            else "(unknown)"
        )

        # M7 follow-up: SEEDED NPCs block is the authoritative slug list.
        # Omit when empty so pre-M7 callers don't get a "(none)" placeholder.
        if request.seeded_npcs:
            seeded_lines = [f"- {n.slug}  ({n.name}, {n.role})" for n in request.seeded_npcs]
            seeded_section = (
                "SEEDED NPCs (use ONLY these slugs in npc_observations.npc_id):\n"
                + "\n".join(seeded_lines)
                + "\n\n"
            )
        else:
            seeded_section = ""

        user = (
            f"SCENE DESCRIPTION:\n{request.scene_description}\n\n"
            f"SESSION ORDINAL HINT: {session_hint}\n\n"
            f"{seeded_section}"
            f"TURNS:\n{turns_block}\n\n"
            "EXISTING SEMANTIC FACTS (candidates for supersession -- "
            "reference by the `id` in brackets when emitting `supersedes_ids`):\n"
            f"{cand_block}\n\n"
            "Emit the JSON per the system prompt schema."
        )
        return [
            ChatMessage(role="system", content=SUMMARIZER_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user),
        ]

    def parse_response(self, text: str, request: SummarizerRequest) -> SummarizerResponse:
        try:
            return SummarizerResponse.model_validate_json(strip_json_fences(text))
        except ValidationError as exc:
            raise SummarizerProtocolError(
                f"Summarizer returned JSON that did not match SummarizerResponse: {exc}"
            ) from exc
        except ValueError as exc:
            raise SummarizerProtocolError(f"Summarizer returned non-JSON content: {exc}") from exc
