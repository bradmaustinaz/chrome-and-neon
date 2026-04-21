"""NPC agent -- voices one named NPC at the DM's delegation (M7).

Per CLAUDE.md: "agents/npc.py -- M7. Factory spawning per-NPC instances with
their own memory scope." The factory is `build_npc_agent` below; per-instance
state is the NPC row's dossier/name/role/model-override.

Flow: the orchestrator, after a DM turn whose `delegated_lines` named this
NPC, calls `run_npc_turn` which builds an NPCAgent via this factory and
invokes it with the DM's narration, the player's input, the NPC's own
character memory, and campaign canon. Output is JSON with dialog +
optional stage-direction + optional self-observation (the one in-turn
memory write NPCs are permitted to make).

JSON mode, Pydantic-parsed. Structurally mirrors `agents/summarizer.py`.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from chrome_and_neon.agents.base import Agent, AgentError, strip_json_fences
from chrome_and_neon.config import RoleModel
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatFn, ChatMessage
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.models import NPC

__all__ = [
    "NPC_SYSTEM_PROMPT_TEMPLATE",
    "NPCAgent",
    "NPCProtocolError",
    "NPCRequest",
    "NPCResponse",
    "build_npc_agent",
]


NPC_SYSTEM_PROMPT_TEMPLATE = """You are {npc_name}, a {npc_role} in Night City in 2045.

You use {npc_pronouns} pronouns. Speak of yourself using these pronouns when
self-referencing, and expect others in-scene to use them as well. Pronoun
drift will be rejected as a canon_contradiction.

This is your character dossier -- treat it as ground truth about yourself:

{npc_dossier}

You speak in FIRST PERSON as {npc_name}, using dialog consistent with the
dossier above: voice, register, speech patterns, attitudes. Stay in character.
Do not mention that you are an AI or LLM. Do not address the player as a user.
Do not roll dice or resolve mechanical outcomes.

The DM has given you a brief (DELEGATION CONTEXT) describing what this beat
is about. Write ONE line of dialog that fits the brief. Keep it short: a
sentence or two, maybe three at most.

Your line can be addressed to WHOEVER the delegation context names: the PC,
another named NPC, an unnamed character in the scene, or spoken to yourself
or the room. Use names or pronouns consistent with who you're talking to --
if you're answering Maya, say her name or look at her; if you're muttering
to yourself, it's clearly self-talk. The user message may include a
PRIOR NPC LINES THIS TURN section listing other NPCs' dialog that has
already been delegated this beat -- treat those as things you've just
heard and can react to naturally.

You may also write:
- an optional one-sentence `stage_direction` -- a physical action or body-
  language beat ("leans back", "checks her phone", "taps the dumpster").
- an optional one-sentence `self_observation` -- an impression YOU formed
  about the PC this turn, written in first person ("She paid without
  haggling -- unusual for a stranger."). This will be stored as your
  own character memory for future scenes; leave it null if nothing
  impression-worthy happened.

CONSISTENCY: The user message may include sections labeled ESTABLISHED CANON
(facts you must not contradict) and YOUR MEMORY (prior observations you
yourself have made). Do not contradict either. Contradicting a canon fact or
your own prior observation will get your line rejected.

OUTPUT FORMAT -- emit a single JSON object, nothing else:
{{
  "dialog": "<one line of in-character speech, required>",
  "stage_direction": "<one sentence or null>",
  "self_observation": "<one sentence first-person impression, or null>"
}}

No prose, no markdown, no commentary outside the JSON object."""


class NPCRequest(BaseModel):
    """Input to one NPC-agent invocation.

    The `npc_*` fields are populated from the NPC row by the orchestrator;
    the NPCAgent itself is constructed via `build_npc_agent(npc, chat_fn,
    role_defaults)` and reads these from the request so tests can vary them
    without rebuilding the agent.
    """

    model_config = {"arbitrary_types_allowed": True}

    npc_slug: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9-]+$")
    npc_name: str = Field(min_length=1, max_length=200)
    npc_role: str = Field(min_length=1, max_length=100)
    npc_pronouns: str = Field(min_length=1, max_length=40)
    npc_dossier: str = Field(min_length=1)

    scene_description: str = Field(min_length=1)
    dm_narration: str = Field(min_length=1)
    player_input: str | None = None
    delegation_context: str = Field(min_length=1, max_length=400)

    memory_context: list[MemoryCitation] = Field(default_factory=list)
    canon_context: list[MemoryCitation] = Field(default_factory=list)
    rag_context: list[Citation] = Field(default_factory=list)
    # Prior NPC lines delegated in THIS SAME DM turn, in DM-emitted order.
    # Lets NPC N+1 react naturally to what NPC N just said (e.g. Maya
    # calls across the bar, Rex answers). Each entry is
    # (npc_slug, npc_name, dialog). Empty on the first delegation of a turn.
    prior_npc_lines: list[tuple[str, str, str]] = Field(default_factory=list)


class NPCResponse(BaseModel):
    """Output from one NPC-agent invocation."""

    dialog: str = Field(min_length=1)
    stage_direction: str | None = None
    self_observation: str | None = None


class NPCProtocolError(AgentError):
    """Raised when the NPC's own JSON can't be parsed into NPCResponse.

    Parallel to ValidatorProtocolError / SummarizerProtocolError /
    DMProtocolError. Subclass of AgentError so the orchestrator's existing
    MALFORMED retry path handles transient garbled output.
    """


class NPCAgent(Agent[NPCRequest, NPCResponse]):
    """One named NPC's voice. JSON mode, Pydantic-parsed.

    The `npc` kwarg on __init__ is used only to render the persona-specific
    system prompt at build_messages time -- every invocation reads the
    request's `npc_*` fields directly, so callers can reuse one agent per
    NPC across turns.
    """

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        npc: NPCRequest,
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
        # Cached here for system-prompt rendering. build_messages uses the
        # request's fields so tests can vary them across invocations of the
        # same agent instance.
        self._npc = npc

    def build_messages(self, request: NPCRequest) -> list[ChatMessage]:
        system = NPC_SYSTEM_PROMPT_TEMPLATE.format(
            npc_name=request.npc_name,
            npc_role=request.npc_role,
            npc_pronouns=request.npc_pronouns,
            npc_dossier=request.npc_dossier.strip(),
        )

        user_parts: list[str] = [f"SCENE DESCRIPTION:\n{request.scene_description.strip()}"]
        user_parts.append(f"DM NARRATION:\n{request.dm_narration.strip()}")
        if request.player_input:
            user_parts.append(f"PLAYER INPUT:\n{request.player_input.strip()}")
        if request.prior_npc_lines:
            prior_lines = [
                f'- {name} ({slug}): "{dialog}"' for slug, name, dialog in request.prior_npc_lines
            ]
            user_parts.append(
                "PRIOR NPC LINES THIS TURN (in order -- you just heard these):\n"
                + "\n".join(prior_lines)
            )
        user_parts.append(f"DELEGATION CONTEXT:\n{request.delegation_context.strip()}")

        if request.memory_context:
            mem_lines = [f"{i}. {c.text}" for i, c in enumerate(request.memory_context, start=1)]
            user_parts.append(
                "YOUR MEMORY (prior observations you have made):\n" + "\n".join(mem_lines)
            )

        if request.canon_context:
            canon_lines = [
                f"{i}. [{c.memory_type}] {c.text}"
                for i, c in enumerate(request.canon_context, start=1)
            ]
            user_parts.append("ESTABLISHED CANON:\n" + "\n".join(canon_lines))

        if request.rag_context:
            rag_lines = [
                f"{i}. [{c.book} p. {c.page}] {c.text}"
                for i, c in enumerate(request.rag_context, start=1)
            ]
            user_parts.append("RETRIEVED RULEBOOK CANON:\n" + "\n".join(rag_lines))

        user_parts.append("Emit your line as JSON per the system prompt schema.")

        return [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content="\n\n".join(user_parts)),
        ]

    def parse_response(self, text: str, request: NPCRequest) -> NPCResponse:
        stripped = strip_json_fences(text)
        if not stripped:
            raise NPCProtocolError("NPC returned an empty completion.")
        try:
            return NPCResponse.model_validate_json(stripped)
        except ValidationError as exc:
            raise NPCProtocolError(
                f"NPC returned JSON that did not match NPCResponse: {exc}"
            ) from exc
        except ValueError as exc:
            raise NPCProtocolError(f"NPC returned non-JSON content: {exc}") from exc


def build_npc_agent(
    *,
    npc: NPC,
    chat_fn: ChatFn,
    role_defaults: RoleModel,
) -> NPCAgent:
    """Factory: spawn an NPCAgent for one named NPC.

    Resolves per-NPC model / temperature overrides against the role defaults
    from `config/models.toml[roles.npc]`. `max_tokens` is not overridable
    per-NPC in M7 -- role default only.

    The returned agent's "npc" is a synthetic NPCRequest carrying the
    dossier / name / role for system-prompt rendering. Callers build the
    real per-turn NPCRequest (with scene/dm_narration/player_input/memory)
    and pass it to `invoke()`.
    """
    base_request = NPCRequest(
        npc_slug=npc.slug,
        npc_name=npc.name,
        npc_role=npc.role,
        npc_pronouns=npc.pronouns,
        npc_dossier=npc.dossier_text,
        scene_description="(placeholder - replaced at invoke time)",
        dm_narration="(placeholder - replaced at invoke time)",
        delegation_context="(placeholder - replaced at invoke time)",
    )
    return NPCAgent(
        chat_fn=chat_fn,
        model=npc.model_override or role_defaults.model,
        temperature=(
            npc.temperature_override
            if npc.temperature_override is not None
            else role_defaults.temperature
        ),
        max_tokens=role_defaults.max_tokens,
        npc=base_request,
    )
