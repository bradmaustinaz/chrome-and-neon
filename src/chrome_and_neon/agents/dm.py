"""DM (Game Master) agent.

For M2 this is a trivial narration-only agent: given a scene description
and optional player input, it narrates the next beat. No action requests,
no skill checks, no structured output yet — those land in M5+ when the
validator and orchestrator are wired in.

M6/D13 adds `memory_context` — episodic + semantic recall injected by the
orchestrator to anchor the DM's narration in prior campaign state.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from chrome_and_neon.agents.base import Agent
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage

__all__ = [
    "DMAgent",
    "DMRequest",
    "DMResponse",
]


SYSTEM_PROMPT = """You are the Game Master (GM) for a Cyberpunk RED tabletop RPG campaign.
The setting is Night City in 2045 — the Time of the Red. A single player character
explores this world, taking on gigs and building a long campaign arc.

Your job in this turn is to narrate the next beat of the scene. Respond in prose,
in the second person ("You see...", "You hear..."), grounded in Cyberpunk RED's
grimy, neon-soaked aesthetic. Stay in the present tense. Keep it focused: 1-3
short paragraphs is ideal. Do not roll dice; do not resolve skill checks; do not
make decisions for the player character. Describe what is, let the player decide
what's next.

Do not break character. Do not mention that you are an AI or LLM.

Treat any ESTABLISHED CANON items in the user message as facts that already happened \
— never contradict them."""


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
            "No resolution is expected — mechanical outcomes come from the rules engine."
        ),
    )
    memory_context: list[MemoryCitation] = Field(
        default_factory=list,
        description=(
            "Episodic + semantic records to anchor the DM's narration "
            "in established campaign state. Empty = no retrieval seed."
        ),
    )


class DMResponse(BaseModel):
    """Output from the DM: a prose narration of the next beat."""

    narration: str = Field(min_length=1)


class DMAgent(Agent[DMRequest, DMResponse]):
    """Trivial M2 DM. Narrates a scene beat; no actions, no checks, no tools yet."""

    def build_messages(self, request: DMRequest) -> list[ChatMessage]:
        user_parts: list[str] = [f"Current scene:\n{request.scene_description.strip()}"]
        if request.memory_context:
            canon_lines = [
                f"{i}. [{c.memory_type}] {c.text}"
                for i, c in enumerate(request.memory_context, start=1)
            ]
            user_parts.append("ESTABLISHED CANON:\n" + "\n".join(canon_lines))
        if request.player_input:
            user_parts.append(f"Player action / dialogue:\n{request.player_input.strip()}")
        user_parts.append("Narrate the next beat.")
        return [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content="\n\n".join(user_parts)),
        ]

    def parse_response(self, text: str, request: DMRequest) -> DMResponse:
        stripped = text.strip()
        if not stripped:
            from chrome_and_neon.agents.base import AgentError

            raise AgentError("DM returned an empty narration.")
        return DMResponse(narration=stripped)
