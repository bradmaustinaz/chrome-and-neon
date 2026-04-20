"""Tests for chrome_and_neon.agents.dm."""

from __future__ import annotations

import pytest

from chrome_and_neon.agents.base import AgentError
from chrome_and_neon.agents.dm import SYSTEM_PROMPT, DMAgent, DMRequest
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        return ChatResponse(content=self.content, model=model)


def test_dm_build_messages_uses_system_prompt() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(DMRequest(scene_description="A rainy alley."))
    assert len(msgs) == 2
    assert msgs[0].role == "system"
    assert msgs[0].content == SYSTEM_PROMPT
    assert msgs[1].role == "user"
    assert "A rainy alley." in msgs[1].content


def test_dm_build_messages_omits_player_input_if_none() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(DMRequest(scene_description="Scene open"))
    assert "Player action" not in msgs[1].content


def test_dm_build_messages_includes_player_input() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(
        DMRequest(scene_description="At a ripperdoc.", player_input="I ask for the Kerenzikov.")
    )
    assert "At a ripperdoc." in msgs[1].content
    assert "Kerenzikov" in msgs[1].content


def test_dm_invoke_returns_narration() -> None:
    agent = DMAgent(chat_fn=_FakeChat("The neon flickers..."), model="m")
    result = agent.invoke(DMRequest(scene_description="Open."))
    assert result.narration == "The neon flickers..."


def test_dm_strips_whitespace() -> None:
    agent = DMAgent(chat_fn=_FakeChat("  \n  Dark alley.  \n  "), model="m")
    result = agent.invoke(DMRequest(scene_description="x"))
    assert result.narration == "Dark alley."


def test_dm_rejects_empty_narration() -> None:
    agent = DMAgent(chat_fn=_FakeChat("   "), model="m")
    with pytest.raises(AgentError):
        agent.invoke(DMRequest(scene_description="x"))


def test_dm_request_rejects_empty_scene() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DMRequest(scene_description="")


# ---------------------------------------------------------------------------
# D13 — memory_context rendering
# ---------------------------------------------------------------------------


def _mk_citation(text: str, *, memory_type: str) -> MemoryCitation:
    return MemoryCitation(
        text=text,
        memory_type=memory_type,
        chroma_id=f"fake-{memory_type}-{hash(text) & 0xFFFF:04x}",
        scene_id=1,
        turn_id_first=None,
        turn_id_last=None,
        subject=None,
        created_at_iso="2026-01-01T00:00:00+00:00",
        score=0.9,
    )


def test_build_messages_renders_memory_context_when_non_empty() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    req = DMRequest(
        scene_description="Alley.",
        memory_context=[
            _mk_citation("Rain started.", memory_type="episodic"),
            _mk_citation("Maya owes the PC a favor.", memory_type="semantic"),
        ],
    )
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "ESTABLISHED CANON:" in user
    assert "1. [episodic] Rain started." in user
    assert "2. [semantic] Maya owes the PC a favor." in user


def test_build_messages_omits_canon_block_when_empty() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(DMRequest(scene_description="Alley."))
    assert "ESTABLISHED CANON:" not in msgs[1].content
