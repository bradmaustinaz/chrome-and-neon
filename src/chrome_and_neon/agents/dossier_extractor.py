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
    """Typed list of semantic facts extracted from the dossier.

    Each fact reuses `SemanticFactInput` so downstream writers accept the
    same shape the summarizer emits. `supersedes_ids` is always empty at
    seed time -- there is no prior canon to supersede.

    `facts` is REQUIRED in the output JSON (no default) so that a response
    missing the key fails as malformed rather than silently returning zero
    facts -- that would silently skip dossier extraction on protocol drift.
    An empty list is fine (and valid for a trivial dossier) as long as the
    key is explicitly present.
    """

    facts: list[SemanticFactInput]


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
pronouns) and produce a list of typed canonical facts that will be written
to the campaign's semantic memory. These facts become ESTABLISHED CANON
from the moment the NPC is seeded -- the validator enforces them on every
subsequent DM and NPC turn, rejecting any narration that contradicts a
canon fact.

Because this output becomes an enforcement constraint on every future
scene, you MUST be conservative. Canon is for IDENTITY-LEVEL facts only.
Extract only what is physically or factually true of the character.
Leave PERFORMANCE at the play table -- the DM and the NPC's own agent
will bring it to life.

Do NOT invent. Extract only. Do NOT paraphrase claims into stronger
exclusivity than the dossier states.

IDENTITY-LEVEL FACTS (emit as canon):
- Pronouns (ONE required fact, using the `pronouns` field verbatim,
  phrased as "<Name> uses <pronouns> pronouns.").
- Cyberware: specific hardware the character has installed (brand, model,
  location, function). Example: "Maya's left arm is a Militech cyberarm."
- Gear / weapons the character carries (brand + model when stated).
- Concrete physical traits: hair color, visible scars, prosthetics,
  distinctive features. Example: "Kai has green hair."
- Hard history: known dates, events they lived through, corporations
  they worked for, prior injuries that left a mark.
- Faction allegiances, alliances, enmities, outstanding debts.
- Roles / occupations / formal titles.
- Location and territory: where they live, where they operate.
- Age, species, notable physiological facts.

PERFORMANCE-LEVEL CONTENT (do NOT emit):
- Speech patterns, dialect, accent, slang habits, address terms.
  Example: do NOT emit "Rex uses 'choom' or 'preem'" -- 'choom' and
  'preem' are universal Night City slang, and even personal-signature
  speech is a voice-direction for the NPC's own agent, not something
  other characters should be prevented from saying.
- Attitudes, preferences, opinions, typical emotional states.
  Example: do NOT emit "Maya is gruff" or "Kai is enthusiastic" --
  these are performance tones, not facts the validator should enforce.
- Mannerisms, body language, tics, habitual gestures. Example: do NOT
  emit "Maya taps her cyberarm when thinking" -- the NPC's own agent
  portrays these; the DM should be free to describe them too.
- Loyalties phrased as personality ("wary of strangers", "loyal to
  paying clients") -- these are stances, not facts.

A strict test: if contradicting the fact would be SURPRISING or BREAK
THE SCENE (Maya suddenly has two flesh arms after you just wrote she
has a cyberarm), it belongs in canon. If contradicting it would be
MERELY OFF-TONE (Maya is warm and effusive today instead of her usual
gruff), it's performance -- leave it out.

Every fact has:
- `fact_text`: a single sentence.
- `subject`: the NPC's display name EXACTLY as provided in the request.
- `fact_category`: one of `npc | location | faction | favor | event | item | other`.
  For dossier extraction you will usually emit `npc` (the fact is about the
  NPC themselves). Use `location` only if the dossier establishes that the
  NPC controls or resides in a named location that itself matters to the
  campaign.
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
  ]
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
