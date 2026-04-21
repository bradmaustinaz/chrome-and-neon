"""Tests for chrome_and_neon.agents.npc (M7 E8 + E8b)."""

from __future__ import annotations

import json

import pytest

from chrome_and_neon.agents.npc import (
    NPCAgent,
    NPCProtocolError,
    NPCRequest,
    NPCResponse,
    build_npc_agent,
)
from chrome_and_neon.config import RoleModel
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.models import NPC


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content
        self.model_seen: str | None = None
        self.temperature_seen: float | None = None
        self.max_tokens_seen: int | None = None
        self.response_format_seen: dict[str, object] | None = None

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        self.model_seen = model
        self.temperature_seen = temperature
        self.max_tokens_seen = max_tokens
        self.response_format_seen = response_format
        return ChatResponse(content=self.content, model=model)


def _npc_json(
    dialog: str,
    stage_direction: str | None = None,
    self_observation: str | None = None,
) -> str:
    return json.dumps(
        {
            "dialog": dialog,
            "stage_direction": stage_direction,
            "self_observation": self_observation,
        }
    )


def _mk_citation(text: str, *, memory_type: str = "npc") -> MemoryCitation:
    return MemoryCitation(
        text=text,
        memory_type=memory_type,
        chroma_id=f"fake-{memory_type}-{hash(text) & 0xFFFF:04x}",
        scene_id=1,
        turn_id_first=None,
        turn_id_last=None,
        subject=None,
        created_at_iso="2026-04-20T12:00:00+00:00",
        score=0.9,
    )


def _mk_rag_citation(text: str) -> Citation:
    return Citation(
        text=text,
        book="Danger Gal Dossier",
        page=14,
        section="Fixers",
        chunk_type="npc_dossier",
        score=0.87,
    )


def _base_req(**overrides: object) -> NPCRequest:
    defaults: dict[str, object] = {
        "npc_slug": "maya",
        "npc_name": "Maya Luxembourg",
        "npc_role": "fixer",
        "npc_pronouns": "she/her",
        "npc_dossier": "Runs a shop out of The Afterlife. Lost her left arm in the 4th Corp War.",
        "scene_description": "A rainy alley behind The Afterlife.",
        "dm_narration": "You step out of the rain, hands visible.",
        "player_input": "You got my chip?",
        "delegation_context": "Maya greets the PC warily, acknowledges the chip.",
        "memory_context": [],
        "canon_context": [],
        "rag_context": [],
    }
    defaults.update(overrides)
    return NPCRequest(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# build_messages
# ---------------------------------------------------------------------------


def test_system_prompt_interpolates_npc_fields() -> None:
    req = _base_req()
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    msgs = agent.build_messages(req)
    system = msgs[0].content
    assert "Maya Luxembourg" in system
    assert "fixer" in system
    assert "lost her left arm" in system.lower()


def test_system_prompt_declares_pronouns() -> None:
    req = _base_req(npc_pronouns="they/them")
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    system = agent.build_messages(req)[0].content
    assert "they/them" in system
    # Prompt must explicitly tell the NPC to use these pronouns when referring
    # to themselves, so first-person pronoun choice doesn't drift.
    assert "pronoun" in system.lower()


def test_factory_propagates_pronouns_into_request() -> None:
    from chrome_and_neon.agents.npc import build_npc_agent

    npc = NPC(
        slug="kai",
        name="Kai Rho",
        role="netrunner",
        pronouns="they/them",
        dossier_text="Lives in the stacks.",
    )
    role = RoleModel(model="anthropic/claude-haiku-4-5", temperature=0.9, max_tokens=1024)

    def _chat(**_: object) -> ChatResponse:
        return ChatResponse(content='{"dialog": "x"}', model="unused")

    agent = build_npc_agent(npc=npc, chat_fn=_chat, role_defaults=role)
    # The base request stored on the agent carries the pronouns.
    assert agent._npc.npc_pronouns == "they/them"  # type: ignore[attr-defined]


def test_build_messages_renders_dm_context_and_player_input() -> None:
    req = _base_req()
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "DM NARRATION" in user
    assert "You step out of the rain" in user
    assert "PLAYER INPUT" in user
    assert "You got my chip?" in user
    assert "DELEGATION CONTEXT" in user
    assert "Maya greets the PC warily" in user


def test_build_messages_renders_own_memory_when_present() -> None:
    req = _base_req(
        memory_context=[
            _mk_citation("The PC paid in eddies last time.", memory_type="npc"),
            _mk_citation("She dislikes ripperdocs in Heywood.", memory_type="npc"),
        ]
    )
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "YOUR MEMORY" in user or "WHAT YOU REMEMBER" in user
    assert "paid in eddies" in user


def test_build_messages_renders_canon_when_present() -> None:
    req = _base_req(
        canon_context=[_mk_citation("Maya owes the PC a favor.", memory_type="semantic")]
    )
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "ESTABLISHED CANON" in user
    assert "owes the PC a favor" in user


def test_build_messages_renders_rag_context_when_present() -> None:
    req = _base_req(rag_context=[_mk_rag_citation("Fixers deal in favors and eddies.")])
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "RETRIEVED RULEBOOK" in user or "RETRIEVED CANON" in user or "RULEBOOK" in user
    assert "Fixers deal in favors" in user


def test_system_prompt_allows_npc_to_address_anyone() -> None:
    """NPC prompt must allow dialog addressed to any present entity --
    the PC, another named NPC, unnamed characters, or self/room. Fixes
    the 'no NPC->NPC dialog' M7 non-goal. Also needs to reference the
    PRIOR NPC LINES block so the LLM knows it may see peer dialog."""
    req = _base_req()
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    system = agent.build_messages(req)[0].content.lower()
    assert "address" in system or "addressed" in system
    assert "another named npc" in system or "another npc" in system
    assert "prior npc lines" in system


def test_build_messages_renders_prior_npc_lines_when_present() -> None:
    """When an earlier NPC in the same turn has already spoken, the later
    NPC's user message must include their dialog so it can react
    naturally. Each entry renders as 'Name (slug): "dialog"'."""
    req = _base_req(
        prior_npc_lines=[
            ("maya", "Maya Luxembourg", "Rex, tell me the backup's ready."),
        ]
    )
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    user = agent.build_messages(req)[1].content
    assert "PRIOR NPC LINES THIS TURN" in user
    assert "Maya Luxembourg" in user
    assert "tell me the backup's ready" in user


def test_build_messages_omits_prior_npc_lines_when_empty() -> None:
    """First NPC delegation in a turn has no prior lines -- block omitted."""
    req = _base_req()
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    user = agent.build_messages(req)[1].content
    assert "PRIOR NPC LINES THIS TURN" not in user


def test_build_messages_omits_optional_blocks_when_empty() -> None:
    req = _base_req()
    agent = NPCAgent(chat_fn=_FakeChat(""), model="m", npc=req)
    user = agent.build_messages(req)[1].content
    # Memory / canon / RAG blocks all omitted when empty.
    assert "YOUR MEMORY" not in user and "WHAT YOU REMEMBER" not in user
    assert "ESTABLISHED CANON" not in user
    assert "RETRIEVED RULEBOOK" not in user and "RETRIEVED CANON" not in user


# ---------------------------------------------------------------------------
# parse_response — happy path + protocol errors
# ---------------------------------------------------------------------------


def test_parse_response_happy_path() -> None:
    chat = _FakeChat(
        _npc_json(
            '"Took you long enough, choom."',
            stage_direction="leans against the dumpster",
            self_observation="The PC came alone this time.",
        )
    )
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    resp = agent.invoke(_base_req())
    assert isinstance(resp, NPCResponse)
    assert resp.dialog == '"Took you long enough, choom."'
    assert resp.stage_direction == "leans against the dumpster"
    assert resp.self_observation == "The PC came alone this time."


def test_parse_response_allows_null_optional_fields() -> None:
    chat = _FakeChat(_npc_json('"Hi."'))  # both optionals absent -> None
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    resp = agent.invoke(_base_req())
    assert resp.dialog == '"Hi."'
    assert resp.stage_direction is None
    assert resp.self_observation is None


def test_parse_response_rejects_empty_dialog() -> None:
    chat = _FakeChat(_npc_json(""))
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    with pytest.raises(NPCProtocolError):
        agent.invoke(_base_req())


def test_parse_response_rejects_non_json() -> None:
    chat = _FakeChat("just raw prose, no JSON here")
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    with pytest.raises(NPCProtocolError):
        agent.invoke(_base_req())


def test_parse_response_strips_markdown_code_fences() -> None:
    """Haiku via OpenRouter occasionally wraps JSON in ```json...``` fences
    despite response_format=json_object. Parse must tolerate that."""
    fenced = "```json\n" + _npc_json('"Hi choom."') + "\n```"
    chat = _FakeChat(fenced)
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    resp = agent.invoke(_base_req())
    assert resp.dialog == '"Hi choom."'


def test_parse_response_strips_plain_code_fences() -> None:
    fenced = "```\n" + _npc_json('"Hi."') + "\n```"
    chat = _FakeChat(fenced)
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    resp = agent.invoke(_base_req())
    assert resp.dialog == '"Hi."'


def test_parse_response_extracts_from_leading_prose() -> None:
    """Live smoke caught Sonnet emitting prose before a fenced JSON block.
    The parser should find the first JSON object and ignore surrounding text."""
    noisy = "The NPC speaks as follows:\n```json\n" + _npc_json('"Hi."') + "\n```\n(fin)"
    chat = _FakeChat(noisy)
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    resp = agent.invoke(_base_req())
    assert resp.dialog == '"Hi."'


def test_parse_response_extracts_first_of_concatenated_objects() -> None:
    """Live smoke caught the validator emitting two JSON verdicts concatenated.
    Extract only the first object; drop trailing content."""
    concat = _npc_json('"Line one."') + _npc_json('"Line two."')
    chat = _FakeChat(concat)
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    resp = agent.invoke(_base_req())
    assert resp.dialog == '"Line one."'


def test_parse_response_rejects_missing_dialog_key() -> None:
    chat = _FakeChat('{"stage_direction": "leans"}')
    agent = NPCAgent(chat_fn=chat, model="m", npc=_base_req())
    with pytest.raises(NPCProtocolError):
        agent.invoke(_base_req())


def test_agent_uses_json_response_format() -> None:
    chat = _FakeChat(_npc_json('"x"'))
    NPCAgent(chat_fn=chat, model="m", npc=_base_req()).invoke(_base_req())
    assert chat.response_format_seen == {"type": "json_object"}


# ---------------------------------------------------------------------------
# build_npc_agent factory (E8b)
# ---------------------------------------------------------------------------


def _chat_stub(**_: object) -> ChatResponse:
    return ChatResponse(content=_npc_json('"x"'), model="unused")


def test_factory_uses_role_defaults_when_npc_has_no_override() -> None:
    npc = NPC(
        slug="maya",
        name="Maya",
        role="fixer",
        pronouns="she/her",
        dossier_text="x",
    )
    role = RoleModel(
        model="anthropic/claude-haiku-4-5",
        temperature=0.9,
        max_tokens=1024,
    )
    agent = build_npc_agent(npc=npc, chat_fn=_chat_stub, role_defaults=role)
    assert agent.model == "anthropic/claude-haiku-4-5"
    assert agent.temperature == 0.9
    assert agent.max_tokens == 1024


def test_factory_uses_model_override_when_set() -> None:
    npc = NPC(
        slug="rex",
        name="Rex",
        role="solo",
        pronouns="he/him",
        dossier_text="x",
        model_override="anthropic/claude-opus-4-7",
    )
    role = RoleModel(model="anthropic/claude-haiku-4-5", temperature=0.9, max_tokens=1024)
    agent = build_npc_agent(npc=npc, chat_fn=_chat_stub, role_defaults=role)
    assert agent.model == "anthropic/claude-opus-4-7"
    # Temperature falls back to role default since override is None.
    assert agent.temperature == 0.9


def test_factory_uses_temperature_override_when_set() -> None:
    npc = NPC(
        slug="kai",
        name="Kai",
        role="netrunner",
        pronouns="they/them",
        dossier_text="x",
        temperature_override=0.4,
    )
    role = RoleModel(model="anthropic/claude-haiku-4-5", temperature=0.9, max_tokens=1024)
    agent = build_npc_agent(npc=npc, chat_fn=_chat_stub, role_defaults=role)
    assert agent.temperature == 0.4
    # Model falls back to role default.
    assert agent.model == "anthropic/claude-haiku-4-5"
