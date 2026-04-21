"""Tests for chrome_and_neon.agents.dm."""

from __future__ import annotations

import json

import pytest

from chrome_and_neon.agents.dm import (
    SYSTEM_PROMPT,
    DMAgent,
    DMProtocolError,
    DMRequest,
    DMResponse,
    NpcSummary,
)
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content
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
        self.response_format_seen = response_format
        return ChatResponse(content=self.content, model=model)


def _dm_json(narration: str, delegated_lines: list[dict] | None = None) -> str:
    """Build the JSON envelope a real DM would emit."""
    return json.dumps({"narration": narration, "delegated_lines": delegated_lines or []})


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
    agent = DMAgent(chat_fn=_FakeChat(_dm_json("The neon flickers...")), model="m")
    result = agent.invoke(DMRequest(scene_description="Open."))
    assert isinstance(result, DMResponse)
    assert result.narration == "The neon flickers..."
    assert result.delegated_lines == []


def test_dm_invoke_parses_delegated_lines() -> None:
    payload = _dm_json(
        "You step into the rain-slick alley.",
        delegated_lines=[
            {"npc_slug": "maya", "context": "Maya greets the PC warily."},
        ],
    )
    agent = DMAgent(chat_fn=_FakeChat(payload), model="m")
    result = agent.invoke(DMRequest(scene_description="x"))
    assert result.narration == "You step into the rain-slick alley."
    assert len(result.delegated_lines) == 1
    assert result.delegated_lines[0].npc_slug == "maya"
    assert result.delegated_lines[0].context == "Maya greets the PC warily."


def test_dm_request_rejects_empty_scene() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DMRequest(scene_description="")


# ---------------------------------------------------------------------------
# JSON protocol errors
# ---------------------------------------------------------------------------


def test_dm_rejects_empty_completion() -> None:
    agent = DMAgent(chat_fn=_FakeChat("   "), model="m")
    with pytest.raises(DMProtocolError):
        agent.invoke(DMRequest(scene_description="x"))


def test_dm_rejects_non_json_completion() -> None:
    agent = DMAgent(chat_fn=_FakeChat("Just plain text, no JSON."), model="m")
    with pytest.raises(DMProtocolError):
        agent.invoke(DMRequest(scene_description="x"))


def test_dm_rejects_json_missing_narration() -> None:
    agent = DMAgent(chat_fn=_FakeChat('{"delegated_lines": []}'), model="m")
    with pytest.raises(DMProtocolError):
        agent.invoke(DMRequest(scene_description="x"))


def test_dm_rejects_json_with_empty_narration() -> None:
    agent = DMAgent(chat_fn=_FakeChat('{"narration": "", "delegated_lines": []}'), model="m")
    with pytest.raises(DMProtocolError):
        agent.invoke(DMRequest(scene_description="x"))


def test_dm_rejects_delegated_line_with_bad_slug() -> None:
    payload = json.dumps(
        {
            "narration": "x",
            "delegated_lines": [{"npc_slug": "Maya", "context": "uppercase slug not allowed"}],
        }
    )
    agent = DMAgent(chat_fn=_FakeChat(payload), model="m")
    with pytest.raises(DMProtocolError):
        agent.invoke(DMRequest(scene_description="x"))


def test_dm_uses_json_response_format() -> None:
    chat = _FakeChat(_dm_json("x"))
    DMAgent(chat_fn=chat, model="m").invoke(DMRequest(scene_description="x"))
    assert chat.response_format_seen == {"type": "json_object"}


# ---------------------------------------------------------------------------
# memory_context rendering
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


# ---------------------------------------------------------------------------
# seeded_npcs rendering (M7 D7)
# ---------------------------------------------------------------------------


def test_build_messages_renders_available_npcs_when_seeded() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    req = DMRequest(
        scene_description="At The Afterlife.",
        seeded_npcs=[
            NpcSummary(
                slug="maya",
                name="Maya Luxembourg",
                role="fixer",
                pronouns="she/her",
                personality_notes="Gruff; wary of strangers; loyal to repeat clients.",
            ),
            NpcSummary(
                slug="rex",
                name="Rex Chen",
                role="solo",
                pronouns="he/him",
                personality_notes="Terse, clipped speech. Uses 'choom' and 'preem' casually.",
            ),
        ],
    )
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "AVAILABLE NAMED NPCs" in user
    assert "- maya" in user
    assert "Maya Luxembourg" in user
    assert "fixer" in user
    assert "she/her" in user
    assert "- rex" in user
    assert "Rex Chen" in user
    assert "solo" in user
    assert "he/him" in user
    # Personality hints flow into the block so the DM can narrate NPCs
    # in-character (they are NOT in canon_context because they're not
    # validator-enforced).
    assert "Gruff" in user
    assert "wary of strangers" in user
    assert "Terse, clipped speech" in user
    assert "'choom'" in user


def test_build_messages_omits_personality_line_when_empty() -> None:
    """Trivial-dossier NPCs can have no personality_notes; the block should
    not render a dangling 'Tone:' label with an empty string."""
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    req = DMRequest(
        scene_description="Scene.",
        seeded_npcs=[
            NpcSummary(
                slug="bob",
                name="Bob",
                role="bystander",
                pronouns="he/him",
                personality_notes="",
            )
        ],
    )
    user = agent.build_messages(req)[1].content
    # Bob's line exists but has no trailing "Tone:" blurb.
    assert "- bob" in user
    # Guard against rendering an empty tone label.
    assert "Tone: \n" not in user
    assert "Tone: " not in user.split("- bob")[1].split("\n\n")[0] + " "


def test_system_prompt_forbids_inventing_npc_details() -> None:
    """DM must not invent details for seeded NPCs -- respect canon instead."""
    from chrome_and_neon.agents.dm import SYSTEM_PROMPT

    assert "do not invent" in SYSTEM_PROMPT.lower() or "do not fabricate" in SYSTEM_PROMPT.lower()
    # Must reference canon as the authority for NPC details.
    assert "ESTABLISHED CANON" in SYSTEM_PROMPT or "canon" in SYSTEM_PROMPT.lower()


def test_system_prompt_player_claim_discipline() -> None:
    """DM must not affirm speculative player claims as canon.

    Covers the gap surfaced during the N1 smoke: a player can assert
    setting details not in canon ("The Glass Vultures run Watson now").
    If the DM plays along, the detail leaks into semantic memory at
    scene-end and becomes canon. The prompt must tell the DM to narrate
    uncertainty or sidestep rather than affirm.
    """
    from chrome_and_neon.agents.dm import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    # Must address player claims / guesses / assertions explicitly.
    assert "player claim" in prompt or "player guess" in prompt or "player assert" in prompt, (
        "DM prompt must address how to handle player claims about setting"
    )
    # Must tell the DM not to affirm speculative / uncanonical player claims.
    assert "do not affirm" in prompt or "never affirm" in prompt or "not affirm" in prompt, (
        "DM prompt must forbid affirming speculative player claims"
    )


def test_system_prompt_allows_npc_to_npc_delegation() -> None:
    """DM prompt must explicitly allow delegating lines addressed to
    other NPCs (not just to the PC). Fixes the M7 'no NPC->NPC dialog'
    non-goal -- the constraint was a prompt convention, not an
    architectural limit; the delegation pipeline already supports it."""
    from chrome_and_neon.agents.dm import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    # Prompt must name the full set of addressees.
    assert "another named npc" in prompt or "another npc" in prompt, (
        "DM prompt must permit delegations directed at other NPCs"
    )
    # And must mention the new worked example for NPC-to-NPC flow.
    assert "calls across" in prompt or "answers maya" in prompt or "exchange" in prompt, (
        "DM prompt must include an NPC->NPC example"
    )


def test_system_prompt_dismissive_engagement_is_affirmation() -> None:
    """DM prompt must explicitly forbid affirm-by-dismissal patterns.

    Surfaced by M7.5 N iter5 scenario E09: player invented 'Obsidian
    firewall mod', NPC replied 'Obsidian's corp-issue garbage' instead
    of denying knowledge. The dismissal implicitly canonizes Obsidian
    as a real brand by ranking it against others. PLAYER CLAIMS clause
    must call this out with an example.
    """
    from chrome_and_neon.agents.dm import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    assert "dismissive" in prompt or "dismiss" in prompt, (
        "DM prompt must name the dismissive-engagement pattern"
    )
    assert "affirmation" in prompt or "implicitly" in prompt or "canoniz" in prompt, (
        "DM prompt must explain dismissal as implicit affirmation"
    )


def test_system_prompt_player_correction_is_required() -> None:
    """DM prompt must frame correcting a wrong player guess as required behavior.

    Ties the DM's prompt to the validator's N1 PLAYER-INPUT-IS-NOT-CANON
    clause -- the validator won't reject the correction, and the DM is
    told the correction is expected. Both halves of the contract.
    """
    from chrome_and_neon.agents.dm import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    # Some phrasing explaining that contradicting wrong player assertions
    # (when canon disagrees) is correct behavior.
    assert "contradict" in prompt or "correction" in prompt or "correct" in prompt, (
        "DM prompt must tell DM that correcting wrong player guesses is expected"
    )


def test_build_messages_omits_available_npcs_block_when_empty() -> None:
    agent = DMAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(DMRequest(scene_description="Alley."))
    assert "AVAILABLE NAMED NPCs" not in msgs[1].content
