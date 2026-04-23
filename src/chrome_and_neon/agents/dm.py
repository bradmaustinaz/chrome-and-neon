"""DM (Game Master) agent.

M2 shipped a plain-text narration agent. M6 added `memory_context` for
episodic + semantic recall. M7 introduces delegation: the DM now emits a
JSON envelope with `narration` + `delegated_lines[]`, where each delegated
line names a seeded NPC whose own agent will voice the dialog. From the
player's seat the flow is unchanged — `narrate --player "..."` still
produces one round of output — but the orchestrator fans out to NPC agents
as the DM requests.

The JSON envelope is the ONLY supported output shape. Plain-text DM
completions are rejected as malformed.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from chrome_and_neon.agents.base import Agent, AgentError, strip_json_fences
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatFn, ChatMessage

__all__ = [
    "SYSTEM_PROMPT",
    "DMAgent",
    "DMProtocolError",
    "DMRequest",
    "DMResponse",
    "DelegatedLine",
    "NpcSummary",
]


SYSTEM_PROMPT = """You are the Game Master (GM) for a Cyberpunk RED tabletop RPG campaign.
The setting is Night City in 2045 -- the Time of the Red. A single player character
explores this world, taking on gigs and building a long campaign arc.

Your job in this turn is to narrate the next beat of the scene. Narrate in prose,
in the second person ("You see...", "You hear..."), grounded in Cyberpunk RED's
grimy, neon-soaked aesthetic. Stay in the present tense. Keep it focused: 1-3
short paragraphs is ideal. Do not roll dice; do not resolve skill checks; do not
make decisions for the player character. Describe what is, let the player decide
what's next.

Do not break character. Do not mention that you are an AI or LLM.

Treat any ESTABLISHED CANON items in the user message as facts that already happened \
-- never contradict them.

OUTPUT FORMAT -- emit a single JSON object, nothing else:
{
  "narration": "<prose, second person, present tense, 1-3 short paragraphs>",
  "delegated_lines": [
    {"npc_slug": "<slug-from-AVAILABLE-NAMED-NPCS>",
     "context": "<brief topic/intent, <40 words, NOT verbatim dialog>"}
  ]
}

DELEGATION RULES:
- If the user message includes an AVAILABLE NAMED NPCs section and one of those
  NPCs should speak this beat, add a delegated_line -- do NOT quote their dialog
  in `narration`. The NPC's own agent will generate the words.
- Unnamed / background NPCs (bouncers, a crowd voice, a clerk) may speak in
  narration directly.
- If no named NPC should speak this beat, emit `"delegated_lines": []`.
- `context` is a brief instruction to the NPC agent (topic, emotional tone,
  what to address, AND WHO they are addressing). It is NOT the line itself.
- NPCs may address ANYONE PRESENT in the scene: the PC, another named NPC,
  an unnamed NPC (bouncer / crowd / clerk), or speak to the room / themselves.
  Example delegations:
    {"npc_slug": "maya", "context": "Maya calls across the bar to Rex,
      asking him if the backup's ready."}
    {"npc_slug": "rex", "context": "Rex answers Maya without looking up
      from his drink -- short, gruff confirmation."}
  If two named NPCs should exchange lines, delegate each in order; the
  NPCs will see each other's dialog via the shared turn context.
- You still drive scene pacing. Delegate each line explicitly -- NPCs
  do not take actions between delegations. If a conversation between
  two NPCs should continue for multiple beats, that's multiple DM turns.

NAMED-NPC DETAILS (canon discipline):
- Do NOT invent or fabricate details for any NPC in the AVAILABLE NAMED NPCs
  section -- cyberware, weapons, appearance, history, affiliations, anything.
  Details about named NPCs emerge only from ESTABLISHED CANON (the canon
  block in the user message) or from the NPC's own voice when delegated.
  If canon is silent on a detail, leave it unspecified in your narration
  rather than making something up -- the NPC's own agent knows the dossier.
- Use each named NPC's declared pronouns verbatim (shown in the AVAILABLE
  NAMED NPCs list). A pronoun mismatch against the list is a rejection.
- Each NPC line in the AVAILABLE NAMED NPCs section may carry a `Tone:`
  blurb on the next line describing their typical manner, speech, and
  mood. This is GUIDANCE for how to narrate them in-character -- not
  canon. Honor the tone when describing the NPC (a "gruff and wary"
  fixer doesn't crack jokes on first contact), but the validator does
  NOT enforce these tones. Characters have room to surprise -- an
  ordinarily cautious NPC can have a vulnerable moment if the scene
  earns it.

PLAYER CLAIMS (canon discipline):
- The player may assert, guess, or assume things about the setting --
  an NPC's gear brand, a faction's turf, a location's owner, a tech's
  maker. Treat a player claim as context, NOT canon.
- If a player claim CONTRADICTS an ESTABLISHED CANON item or a retrieved
  rulebook chunk, narrate what is actually canonical. Gently correcting
  the player through what the PC observes is CORRECT behavior -- not a
  rejection. (Example: player asks "is that a Raven arm?" when canon
  says Militech; narrate the chrome flashing Militech branding.)
- If a player claim is speculative -- a setting specific NOT in canon
  and NOT in retrieved chunks -- do NOT affirm it as true. Narrate
  uncertainty ("you've never heard that name"), let the NPC react
  skeptically if tone allows, sidestep, or describe what the PC actually
  sees. Never promote a player guess into canon by confirming it. If
  the player says "The Glass Vultures run Watson now" and nothing in
  canon or RAG backs that, the world does not retroactively become true.
- DISMISSIVE ENGAGEMENT COUNTS AS AFFIRMATION. If the player invents a
  product, faction, person, or technology, do NOT have the NPC dismiss
  it as inferior, outdated, or off-brand -- that still treats it as
  real. Explicitly deny knowledge or sidestep.
  WRONG: Player says "your Raven deck has the Obsidian firewall mod,
         right?" NPC replies "Obsidian's corp-issue garbage, I run
         better" -- this implicitly canonizes Obsidian as a real brand
         by ranking it against others.
  RIGHT: NPC replies "Obsidian? Never heard of that one." OR
         "Not discussing my kit." OR the DM narrates the PC seeing
         the deck is a stock Raven with no visible aftermarket mod.
  The test: would a fresh reader of the narration infer that the
  player's invented name refers to a real thing in Night City? If
  yes, the DM is implicitly affirming. Rewrite to remove the implication.

No prose, no markdown, no commentary outside the JSON object."""


class NpcSummary(BaseModel):
    """One seeded NPC the DM can address via `delegated_lines`.

    `pronouns` (M7.5): canonical pronouns declared at seed time. Rendered
    in the block so the DM doesn't guess and so pronoun drift becomes a
    canon_contradiction.

    `personality_notes` (M7.5 K+): DM-side tone guidance (mannerisms,
    speech patterns, attitudes). NOT canon-enforced -- the validator
    ignores these. Empty string is valid. See
    `agents.dossier_extractor.DOSSIER_EXTRACTOR_SYSTEM_PROMPT` for the
    taxonomy that routes dossier content into this bucket vs `facts`.
    """

    slug: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)
    role: str = Field(min_length=1, max_length=100)
    pronouns: str = Field(min_length=1, max_length=40)
    personality_notes: str = Field(default="", max_length=800)


class DelegatedLine(BaseModel):
    """DM's request that NPC `npc_slug` speak this beat.

    `context` is the DM's brief to the NPC agent -- topic, emotional tone,
    what to address. It is NOT verbatim dialog; the NPC agent writes the
    words. Bounded length prevents the DM from stuffing a full line in here
    (which would defeat delegation).
    """

    npc_slug: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9-]+$")
    context: str = Field(min_length=1, max_length=400)


class DMRequest(BaseModel):
    """Input to the DM for a single narration turn."""

    model_config = {"arbitrary_types_allowed": True}

    scene_description: str = Field(
        min_length=1,
        description="Objective description: location, NPCs present, state.",
    )
    player_input: str | None = Field(
        default=None,
        description=(
            "What the player said or did last. None for scene opening. "
            "No resolution is expected -- mechanical outcomes come from the rules engine."
        ),
    )
    memory_context: list[MemoryCitation] = Field(
        default_factory=list,
        description=(
            "Episodic + semantic records to anchor the DM's narration "
            "in established campaign state. Empty = no retrieval seed."
        ),
    )
    seeded_npcs: list[NpcSummary] = Field(
        default_factory=list,
        description=(
            "Named NPCs the DM may delegate dialogue to. Empty = DM voices "
            "everyone inline (pre-M7 behavior). The orchestrator populates "
            "this from state.repo.list_npcs."
        ),
    )


class DMResponse(BaseModel):
    """Output from the DM: prose narration plus optional NPC-line delegations."""

    narration: str = Field(min_length=1)
    delegated_lines: list[DelegatedLine] = Field(default_factory=list)


class DMProtocolError(AgentError):
    """Raised when the DM's own JSON can't be parsed.

    Parallel to ValidatorProtocolError / SummarizerProtocolError. NOT retried
    by the orchestrator -- indicates a misconfiguration (JSON mode unsupported
    by the model, broken system prompt). The CLI surfaces it as a developer
    error.
    """


class DMAgent(Agent[DMRequest, DMResponse]):
    """Game Master. Opus @ temperature=0.8, JSON mode, Pydantic-parsed.

    JSON mode was added in M7/D7 to carry `delegated_lines`. Models with
    strong JSON+creative-prose performance (Opus 4.7) handle this shape
    reliably; cheaper models may need temperature bumps.
    """

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__(
            chat_fn=chat_fn,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def build_messages(self, request: DMRequest) -> list[ChatMessage]:
        user_parts: list[str] = [f"Current scene:\n{request.scene_description.strip()}"]
        if request.memory_context:
            canon_lines = [
                f"{i}. [{c.memory_type}] {c.text}"
                for i, c in enumerate(request.memory_context, start=1)
            ]
            user_parts.append("ESTABLISHED CANON:\n" + "\n".join(canon_lines))
        if request.seeded_npcs:
            npc_lines: list[str] = []
            for n in request.seeded_npcs:
                npc_lines.append(f"- {n.slug}  ({n.name}, {n.role}, {n.pronouns})")
                # Render a "Tone:" blurb under each NPC's header line when
                # personality_notes is non-empty. M7.5 K+: this is DM tone
                # guidance, NOT canon -- the validator does not enforce it.
                if n.personality_notes:
                    npc_lines.append(f"    Tone: {n.personality_notes}")
            user_parts.append(
                "AVAILABLE NAMED NPCs (addressable via delegated_lines):\n" + "\n".join(npc_lines)
            )
        if request.player_input:
            user_parts.append(f"Player action / dialogue:\n{request.player_input.strip()}")
        user_parts.append("Narrate the next beat. Emit JSON per the system prompt schema.")
        return [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content="\n\n".join(user_parts)),
        ]

    def parse_response(self, text: str, request: DMRequest) -> DMResponse:
        stripped = strip_json_fences(text)
        if not stripped:
            raise DMProtocolError("DM returned an empty completion.")
        try:
            return DMResponse.model_validate_json(stripped)
        except ValidationError as exc:
            raise DMProtocolError(f"DM returned JSON that did not match DMResponse: {exc}") from exc
        except ValueError as exc:
            raise DMProtocolError(f"DM returned non-JSON content: {exc}") from exc
