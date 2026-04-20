"""Tests for chrome_and_neon.agents.summarizer."""

from __future__ import annotations

import pytest

from chrome_and_neon.agents.summarizer import (
    SummarizerAgent,
    SummarizerProtocolError,
    SummarizerRequest,
    TurnRecord,
)
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
                "messages": messages,
            }
        )
        return ChatResponse(content=self.content, model=model)


def _fake_chat(content: str) -> _FakeChat:
    return _FakeChat(content=content)


def _stub_turns(n: int = 3) -> list[TurnRecord]:
    return [
        TurnRecord(
            ordinal=i,
            player_input=None if i == 1 else f"player line {i}",
            narration=f"narration {i}",
        )
        for i in range(1, n + 1)
    ]


def _stub_request(
    turns: list[TurnRecord] | None = None,
    candidates: list[MemoryCitation] | None = None,
) -> SummarizerRequest:
    return SummarizerRequest(
        scene_description="A ripperdoc clinic in Watson.",
        session_ordinal_hint=1,
        turns=turns if turns is not None else _stub_turns(3),
        existing_fact_candidates=candidates or [],
    )


def _stub_citation(
    subject: str = "Maya Chen",
    text: str = "Maya runs the clinic.",
    created_at_iso: str = "2026-04-19T12:00:00Z",
) -> MemoryCitation:
    return MemoryCitation(
        text=text,
        memory_type="semantic",
        chroma_id=f"sem_{hash(subject + text) & 0xFFFF:04x}",
        scene_id=5,
        turn_id_first=None,
        turn_id_last=None,
        subject=subject,
        created_at_iso=created_at_iso,
        score=0.9,
    )


# --- build_messages ----------------------------------------------------


def test_build_messages_includes_all_turns() -> None:
    req = _stub_request(turns=_stub_turns(3))
    agent = SummarizerAgent(chat_fn=_fake_chat(""), model="m")
    msgs = agent.build_messages(req)
    assert len(msgs) == 2
    assert msgs[0].role == "system"
    user = msgs[1].content
    assert "Turn 1:" in user
    assert "Turn 2:" in user
    assert "Turn 3:" in user
    assert "narration 1" in user
    assert "narration 2" in user
    assert "narration 3" in user


def test_build_messages_renders_existing_fact_candidates() -> None:
    cands = [
        _stub_citation(subject="Maya Chen", text="Maya runs the clinic."),
        _stub_citation(subject="Kai Rho", text="Kai owes a favor."),
    ]
    req = _stub_request(candidates=cands)
    agent = SummarizerAgent(chat_fn=_fake_chat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content
    # Each candidate should be rendered with an LLM-quotable handle.
    assert user.count("[id=") == 2
    assert "Maya Chen" in user
    assert "Kai Rho" in user
    assert "Maya runs the clinic." in user
    assert "Kai owes a favor." in user
    # M6-v2: handles are real chroma_ids so the LLM can quote them back
    # verbatim in `supersedes_ids`.
    for c in cands:
        assert f"[id={c.chroma_id}]" in user


def test_build_messages_handles_empty_candidates() -> None:
    req = _stub_request(candidates=[])
    agent = SummarizerAgent(chat_fn=_fake_chat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content.lower()
    assert "(none" in user


# --- M7 F9: speaker attribution for NPC turns --------------------------


def test_build_messages_attributes_npc_turns(self=None) -> None:
    """When a TurnRecord has speaker_npc_slug set, render 'Turn N (NPC slug):'."""
    turns = [
        TurnRecord(ordinal=1, player_input=None, narration="The alley is quiet."),
        TurnRecord(
            ordinal=2,
            player_input="I approach.",
            narration='"Took you long enough, choom."',
            speaker_npc_slug="maya",
        ),
        TurnRecord(
            ordinal=3,
            player_input=None,
            narration="The rain picks up.",
        ),
    ]
    req = _stub_request(turns=turns)
    agent = SummarizerAgent(chat_fn=_fake_chat(""), model="m")
    user = agent.build_messages(req)[1].content
    assert "Turn 1:" in user
    assert "Turn 2 (NPC maya):" in user
    assert "Turn 3:" in user


def test_system_prompt_documents_npc_attribution() -> None:
    from chrome_and_neon.agents.summarizer import SUMMARIZER_SYSTEM_PROMPT

    assert "NPC" in SUMMARIZER_SYSTEM_PROMPT
    # Must describe the (NPC <slug>) prefix convention.
    assert "(NPC" in SUMMARIZER_SYSTEM_PROMPT


def test_turn_record_default_speaker_is_none() -> None:
    """Pre-M7 callers pass no speaker_npc_slug; default must stay None."""
    t = TurnRecord(ordinal=1, player_input=None, narration="x")
    assert t.speaker_npc_slug is None


# --- M7 follow-up: seeded_npc_slugs in summarizer prompt -----------------


def test_build_messages_renders_seeded_npcs_block() -> None:
    """Summarizer must see the list of real NPC slugs so it doesn't
    hallucinate slugs derived from display names (smoke test found
    'maya-luxembourg' emitted for the seeded slug 'maya')."""
    from chrome_and_neon.agents.dm import NpcSummary

    req = _stub_request(turns=_stub_turns(1))
    req = req.model_copy(
        update={
            "seeded_npcs": [
                NpcSummary(slug="maya", name="Maya Luxembourg", role="fixer", pronouns="she/her"),
                NpcSummary(slug="rex", name="Rex Chen", role="solo", pronouns="he/him"),
            ]
        }
    )
    agent = SummarizerAgent(chat_fn=_fake_chat(""), model="m")
    user = agent.build_messages(req)[1].content
    assert "SEEDED NPCs" in user
    assert "maya" in user
    assert "Maya Luxembourg" in user
    assert "rex" in user


def test_build_messages_omits_seeded_npcs_block_when_empty() -> None:
    req = _stub_request(turns=_stub_turns(1))
    agent = SummarizerAgent(chat_fn=_fake_chat(""), model="m")
    user = agent.build_messages(req)[1].content
    assert "SEEDED NPCs" not in user


def test_system_prompt_forbids_unseeded_npc_slugs() -> None:
    from chrome_and_neon.agents.summarizer import SUMMARIZER_SYSTEM_PROMPT

    # Must tell the LLM to use only slugs from the SEEDED NPCs section.
    assert "SEEDED NPCs" in SUMMARIZER_SYSTEM_PROMPT
    assert "npc_id" in SUMMARIZER_SYSTEM_PROMPT


# --- parse_response ----------------------------------------------------


def test_parse_response_happy_path() -> None:
    text = (
        "{"
        '"episodic_summary":"Watson met Maya in the clinic and scored a Kerenzikov.",'
        '"semantic_facts":[{'
        '"fact_text":"Maya Chen runs the ripperdoc clinic on Heywood 3rd.",'
        '"subject":"Maya Chen",'
        '"fact_category":"npc",'
        '"supersedes_ids":[]}],'
        '"npc_observations":[{'
        '"npc_id":"maya-chen",'
        '"observation_text":"Watson tipped well and did not haggle.",'
        '"observation_kind":"about_pc"}]'
        "}"
    )
    agent = SummarizerAgent(chat_fn=_fake_chat(text), model="m")
    resp = agent.parse_response(text, _stub_request())
    assert resp.episodic_summary.startswith("Watson met Maya")
    assert len(resp.semantic_facts) == 1
    assert resp.semantic_facts[0].subject == "Maya Chen"
    assert resp.semantic_facts[0].fact_category == "npc"
    assert len(resp.npc_observations) == 1
    assert resp.npc_observations[0].npc_id == "maya-chen"
    assert resp.npc_observations[0].observation_kind == "about_pc"


def test_parse_response_minimal() -> None:
    text = (
        "{"
        '"episodic_summary":"Quiet scene, nothing major.",'
        '"semantic_facts":[],'
        '"npc_observations":[]'
        "}"
    )
    agent = SummarizerAgent(chat_fn=_fake_chat(text), model="m")
    resp = agent.parse_response(text, _stub_request())
    assert resp.episodic_summary == "Quiet scene, nothing major."
    assert resp.semantic_facts == []
    assert resp.npc_observations == []


def test_parse_response_rejects_non_json() -> None:
    agent = SummarizerAgent(chat_fn=_fake_chat("not json at all"), model="m")
    with pytest.raises(SummarizerProtocolError):
        agent.parse_response("not json at all", _stub_request())


def test_parse_response_rejects_missing_episodic_summary() -> None:
    text = (
        "{"
        '"semantic_facts":[{'
        '"fact_text":"Something.",'
        '"subject":"X",'
        '"fact_category":"other",'
        '"supersedes_ids":[]}],'
        '"npc_observations":[]'
        "}"
    )
    agent = SummarizerAgent(chat_fn=_fake_chat(text), model="m")
    with pytest.raises(SummarizerProtocolError):
        agent.parse_response(text, _stub_request())


def test_parse_response_rejects_invalid_fact_category() -> None:
    text = (
        "{"
        '"episodic_summary":"A scene happened.",'
        '"semantic_facts":[{'
        '"fact_text":"Something.",'
        '"subject":"X",'
        '"fact_category":"bogus",'
        '"supersedes_ids":[]}],'
        '"npc_observations":[]'
        "}"
    )
    agent = SummarizerAgent(chat_fn=_fake_chat(text), model="m")
    with pytest.raises(SummarizerProtocolError):
        agent.parse_response(text, _stub_request())


def test_parse_response_rejects_invalid_npc_id_pattern() -> None:
    text = (
        "{"
        '"episodic_summary":"A scene happened.",'
        '"semantic_facts":[],'
        '"npc_observations":[{'
        '"npc_id":"Bad ID!",'
        '"observation_text":"noticed something",'
        '"observation_kind":"about_pc"}]'
        "}"
    )
    agent = SummarizerAgent(chat_fn=_fake_chat(text), model="m")
    with pytest.raises(SummarizerProtocolError):
        agent.parse_response(text, _stub_request())


# --- invoke ------------------------------------------------------------


def test_invoke_calls_chat_fn_with_json_response_format() -> None:
    text = '{"episodic_summary":"A quiet scene.","semantic_facts":[],"npc_observations":[]}'
    fake = _fake_chat(text)
    agent = SummarizerAgent(chat_fn=fake, model="sonnet", temperature=0.3)
    resp = agent.invoke(_stub_request())
    assert resp.episodic_summary == "A quiet scene."
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0.3
    assert call["max_tokens"] == 2048
    assert call["model"] == "sonnet"
