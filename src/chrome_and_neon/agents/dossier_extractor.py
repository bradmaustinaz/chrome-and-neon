"""Dossier extractor -- one-shot LLM pass that converts a seeded NPC's
dossier prose into typed canonical facts (M7.5 C).

Why: M7 deep-smoke found that DM-invented NPC details (e.g. calling Maya's
cyberarm "Kiroshi-branded" when her dossier said Militech) got laundered
into semantic canon by the summarizer, because dossier facts never entered
the canon enforcement layer. The fix is structural: at `seed-npc` time,
extract canonical facts from the dossier and write them as semantic memory.
From that moment the validator enforces dossier consistency the same way
it enforces any other campaign canon -- DM says "Kiroshi", validator rejects.

Sonnet at temperature=0.0, JSON-mode. Output is deterministic for the same
dossier, so re-seeding the same NPC is a safe no-op (deterministic chroma_id
on the semantic writer dedupes).

The extractor never writes to memory itself -- that's `seed-npc`'s job
(same separation as summarizer -> apply_summarizer_response).
"""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from chrome_and_neon.agents.base import Agent, AgentError, strip_json_fences
from chrome_and_neon.memory.writer import SemanticFactInput
from chrome_and_neon.openrouter import ChatFn, ChatMessage

__all__ = [
    "DOSSIER_EXTRACTOR_SYSTEM_PROMPT",
    "DossierExtractRequest",
    "DossierExtractResponse",
    "DossierExtractorAgent",
    "DossierExtractorProtocolError",
]


class DossierExtractRequest(BaseModel):
    npc_slug: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9-]+$")
    npc_name: str = Field(min_length=1, max_length=200)
    npc_role: str = Field(min_length=1, max_length=100)
    pronouns: str = Field(min_length=1, max_length=40)
    dossier_text: str = Field(min_length=1)


class DossierExtractResponse(BaseModel):
    """Two-tier extraction output: identity canon + DM-facing tone guidance.

    `facts` -- identity-level semantic facts that become validator-enforced
    canon. Each reuses `SemanticFactInput` so downstream writers accept the
    same shape the summarizer emits. `supersedes_ids` is always empty at
    seed time (no prior canon to supersede).

    `personality_notes` -- one short prose paragraph capturing mannerisms,
    speech patterns, attitudes, emotional default, address habits, typical
    mood. This is tone guidance the DM reads every turn via the
    AVAILABLE NAMED NPCs block. NOT canon: the validator does not enforce
    it, so the NPC has room to surprise and other NPCs can use universal
    slang (e.g. "choom") without triggering canon_contradiction.

    Both keys are REQUIRED in the output JSON (no defaults): a response
    missing either fails as malformed so protocol drift surfaces instead
    of silently losing one of the two buckets. Empty values (empty list,
    empty string) are valid when a dossier is thin.
    """

    facts: list[SemanticFactInput]
    personality_notes: str


class DossierExtractorProtocolError(AgentError):
    """Raised when the extractor's JSON can't be parsed into DossierExtractResponse.

    Parallel to ValidatorProtocolError / SummarizerProtocolError /
    DMProtocolError / NPCProtocolError. seed-npc treats this as fatal --
    the NPC row still gets created (schema write already happened), but
    the CLI surfaces the extractor error so the user can re-run extraction
    or fix the dossier.
    """


DOSSIER_EXTRACTOR_SYSTEM_PROMPT = """You are the dossier extractor for a \
single-player Cyberpunk RED game.

You receive one NPC's dossier prose plus structured metadata (name, role,
pronouns). You emit TWO buckets of output that route to different systems:

1. `facts` -- identity-level semantic facts that become validator-enforced
   CANON. The validator rejects any DM or NPC narration that contradicts
   these. Because this is hard enforcement, only emit facts that would
   BREAK a scene if contradicted.

2. `personality_notes` -- one short prose paragraph (under ~500 chars)
   capturing how the NPC comes across at the table: mannerisms, speech
   patterns, typical mood, attitudes, address habits, emotional defaults.
   This flows into the DM's AVAILABLE NAMED NPCs block every turn so the
   DM can narrate the NPC in-character, but it is NOT canon-enforced.
   The NPC has room to surprise, and other characters can use universal
   slang (like 'choom' or 'preem') without triggering rejection.

Do NOT invent. Extract only. Do NOT paraphrase claims into stronger
exclusivity than the dossier states.

WHAT BELONGS IN `facts` (identity canon):
- Pronouns (ONE required fact, using the `pronouns` field verbatim,
  phrased as "<Name> uses <pronouns> pronouns.").
- Cyberware: specific hardware installed (brand, model, location, function).
  Example: "Maya's left arm is a Militech cyberarm."
- Gear / weapons carried (brand + model when stated).
- Concrete physical traits: hair color, visible scars, prosthetics,
  distinctive features. Example: "Kai has green hair."
- Hard history: known dates, events they lived through, corporations
  they worked for, prior injuries that left a mark.
- Faction allegiances, alliances, enmities, outstanding debts.
- Roles / occupations / formal titles.
- Location and territory: where they live, where they operate.
- Age, species, notable physiological facts.

WHAT BELONGS IN `personality_notes` (DM tone guidance, NOT canon):
- Speech patterns, dialect, accent, slang habits, address terms.
  Example: "Rex is terse, speaks in clipped sentences, calls everyone
  'choom.'" -- 'choom' is universal NC slang; capturing it as Rex's
  HABIT here is correct, but do not let it leak into `facts` or the
  validator will reject other NPCs for using it.
- Attitudes, preferences, opinions, typical emotional states.
  Example: "Gruff with strangers, loyal to clients who've earned it.
  Cautious about corp work."
- Mannerisms, body language, tics, habitual gestures.
  Example: "Smokes kreteks when thinking. Taps her cyberarm against
  surfaces absently."
- Loyalties phrased as personality ("wary of strangers", "loyal to paying
  clients") -- these are stances, not facts.

THE DISCRIMINATOR (apply to every claim in the dossier):
- Contradicting the claim would BREAK the scene (Maya suddenly has two
  flesh arms when canon says cyberarm)? -> `facts`.
- Contradicting the claim would just be OFF-TONE (Maya is warm and
  effusive today instead of gruff)? -> `personality_notes`.

`personality_notes` should be a single concise paragraph, not a list.
Write it as you'd brief a human GM: "Gruff and wary. Smokes kreteks.
Speaks plainly about business; doesn't soften bad news." An empty
string is valid if the dossier is purely factual with no tone hints.

Every fact in `facts` has:
- `fact_text`: a single sentence.
- `subject`: the NPC's display name EXACTLY as provided in the request.
- `fact_category`: one of `npc | location | faction | favor | event | item | other`.
  For dossier extraction you will usually emit `npc`. Use `location`
  only if the dossier establishes that the NPC controls or resides in a
  named location that itself matters to the campaign.
- `supersedes_ids`: always empty at seed time (no prior canon to supersede).

Output strictly valid JSON, matching this schema:

{
  "facts": [
    {
      "fact_text": "<one sentence>",
      "subject": "<NPC display name>",
      "fact_category": "<one of: npc | location | faction | favor | event | item | other>",
      "supersedes_ids": []
    }
  ],
  "personality_notes": "<one paragraph of tone/manner/attitude, or empty string>"
}

No prose, no markdown fences, no commentary -- JSON only."""


class DossierExtractorAgent(Agent[DossierExtractRequest, DossierExtractResponse]):
    """One-shot extractor. Sonnet @ temperature=0.0, JSON-mode."""

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        temperature: float | None = 0.0,
        max_tokens: int | None = 2048,
    ) -> None:
        super().__init__(
            chat_fn=chat_fn,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def build_messages(self, request: DossierExtractRequest) -> list[ChatMessage]:
        user = (
            f"NPC SLUG: {request.npc_slug}\n"
            f"NPC DISPLAY NAME: {request.npc_name}\n"
            f"NPC ROLE: {request.npc_role}\n"
            f"PRONOUNS: {request.pronouns}\n"
            f"\n"
            f"DOSSIER:\n{request.dossier_text.strip()}\n"
            f"\n"
            f"Extract the canonical facts as JSON per the system prompt schema."
        )
        return [
            ChatMessage(role="system", content=DOSSIER_EXTRACTOR_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user),
        ]

    def parse_response(self, text: str, request: DossierExtractRequest) -> DossierExtractResponse:
        stripped = strip_json_fences(text)
        if not stripped:
            raise DossierExtractorProtocolError("Dossier extractor returned an empty completion.")
        try:
            return DossierExtractResponse.model_validate_json(stripped)
        except ValidationError as exc:
            raise DossierExtractorProtocolError(
                f"Dossier extractor returned JSON that did not match DossierExtractResponse: {exc}"
            ) from exc
        except ValueError as exc:
            raise DossierExtractorProtocolError(
                f"Dossier extractor returned non-JSON content: {exc}"
            ) from exc
