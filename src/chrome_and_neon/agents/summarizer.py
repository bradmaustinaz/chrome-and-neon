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

from chrome_and_neon.agents.base import Agent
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
    """

    ordinal: int = Field(ge=1)
    player_input: str | None
    narration: str = Field(min_length=1)


class SummarizerRequest(BaseModel):
    """Input to one summarizer invocation -- one scene's transcript."""

    scene_description: str = Field(min_length=1)
    session_ordinal_hint: int | None = None
    turns: list[TurnRecord] = Field(min_length=1)
    existing_fact_candidates: list[MemoryCitation] = Field(default_factory=list)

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
    "   become campaign canon and the validator treats them as ground truth.\n"
    "   Emit a semantic fact only when:\n"
    "   - the scene established something durable (an NPC's allegiance, a\n"
    "     place's location, a favor owed, an injury or cyberware install),\n"
    "   - the information will matter in LATER scenes (not just this one),\n"
    "   - you can quote a specific subject (noun phrase) for the fact.\n"
    "   Do NOT emit semantic facts for transient events or internal monologue.\n"
    "\n"
    "   Each semantic fact has a `fact_category`, one of:\n"
    "   npc | location | faction | favor | event | item | other\n"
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
        # D12 PROTOCOL NOTE: MemoryCitation (from memory.query) does NOT carry
        # `chroma_id`. That means the handles we render into the prompt below
        # (via `_format_candidate_id`) are NOT real chroma_ids -- they're
        # human/LLM-readable disambiguators built from (subject, created_at).
        # The orchestrator (D12) is responsible for:
        #   (a) fetching candidates together with their chroma_ids,
        #   (b) substituting real handles (e.g. `sem_1`, `sem_2`, ...) into
        #       both the prompt and the mapping table,
        #   (c) translating the LLM's returned `supersedes_ids` handle strings
        #       back to real chroma_ids before calling
        #       `apply_summarizer_response`.
        # This agent stays ignorant of chroma_ids by design: memory.query is
        # the citation consumer, not the summarizer.
        turn_lines = [
            f"Turn {t.ordinal}:\n"
            f"  Player: {t.player_input or '(scene opening -- no player input)'}\n"
            f"  DM: {t.narration}"
            for t in request.turns
        ]
        turns_block = "\n\n".join(turn_lines)

        if request.existing_fact_candidates:
            cand_lines = [
                f"{i}. [id={_format_candidate_id(c)}] ({c.subject or '<no subject>'}) {c.text}"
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
        user = (
            f"SCENE DESCRIPTION:\n{request.scene_description}\n\n"
            f"SESSION ORDINAL HINT: {session_hint}\n\n"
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
            return SummarizerResponse.model_validate_json(text)
        except ValidationError as exc:
            raise SummarizerProtocolError(
                f"Summarizer returned JSON that did not match SummarizerResponse: {exc}"
            ) from exc
        except ValueError as exc:
            raise SummarizerProtocolError(f"Summarizer returned non-JSON content: {exc}") from exc


def _format_candidate_id(c: MemoryCitation) -> str:
    """Format a short handle for one existing-fact candidate in the prompt.

    `MemoryCitation` doesn't carry `chroma_id` (that's a Chroma result-dict
    field unpacked away by `memory.query`), so this function produces a
    `(subject | created_at_date)` pair that's stable enough per campaign
    to let the LLM disambiguate candidates in its `supersedes_ids` output.

    The orchestrator (D12) will replace this handle scheme with real
    chroma_ids once it owns the candidate-fetch path end to end; see
    the D12 PROTOCOL NOTE inside `build_messages` above.
    """
    parts = [c.subject or "?", c.created_at_iso[:10] if c.created_at_iso else "?"]
    return "|".join(parts)
