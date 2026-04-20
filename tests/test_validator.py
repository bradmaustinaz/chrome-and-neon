"""Tests for chrome_and_neon.agents.validator."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from chrome_and_neon.agents.validator import (
    VALIDATOR_SYSTEM_PROMPT,
    Fail,
    Pass,
    RejectionCategory,
    ValidatorAgent,
    ValidatorProtocolError,
    ValidatorRequest,
    ValidatorResponse,
)
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.rag.query import Citation


def test_rejection_category_values() -> None:
    assert RejectionCategory.META_BREAK == "meta_break"
    assert RejectionCategory.INVENTED_OUTCOME == "invented_outcome"
    assert RejectionCategory.RULE_CONTRADICTION == "rule_contradiction"
    assert RejectionCategory.SCENE_CONTRADICTION == "scene_contradiction"
    assert RejectionCategory.MALFORMED == "malformed"


def test_pass_verdict_has_kind_pass() -> None:
    assert Pass().kind == "pass"


def test_fail_verdict_has_kind_fail_and_required_fields() -> None:
    f = Fail(category=RejectionCategory.META_BREAK, reason="broke character")
    assert f.kind == "fail"
    assert f.category == RejectionCategory.META_BREAK
    assert f.reason == "broke character"
    assert f.citation is None


def test_fail_rejects_empty_reason() -> None:
    with pytest.raises(ValidationError):
        Fail(category=RejectionCategory.META_BREAK, reason="")


def test_validator_response_discriminates_pass() -> None:
    r = ValidatorResponse.model_validate({"verdict": {"kind": "pass"}})
    assert isinstance(r.verdict, Pass)


def test_validator_response_discriminates_fail() -> None:
    r = ValidatorResponse.model_validate(
        {
            "verdict": {
                "kind": "fail",
                "category": "meta_break",
                "reason": "Addressed the player as user.",
                "citation": None,
            }
        }
    )
    assert isinstance(r.verdict, Fail)
    assert r.verdict.category == RejectionCategory.META_BREAK


def test_validator_request_fields() -> None:
    req = ValidatorRequest(
        scene_description="A ripperdoc waiting room.",
        player_input="I ask for the Kerenzikov.",
        dm_narration="The doc nods.",
        rag_context=[
            Citation(
                text="chunk text",
                book="Core",
                page=1,
                section="Intro",
                chunk_type="rules",
                score=0.9,
            )
        ],
    )
    assert req.rag_context[0].book == "Core"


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
                "response_format": response_format,
                "messages": messages,
            }
        )
        return ChatResponse(content=self.content, model=model)


def _stub_request() -> ValidatorRequest:
    return ValidatorRequest(
        scene_description="A ripperdoc.",
        player_input=None,
        dm_narration="The doc nods.",
        rag_context=[],
    )


def test_validator_agent_sets_response_format_to_json_object() -> None:
    fake = _FakeChat(content='{"verdict":{"kind":"pass"}}')
    agent = ValidatorAgent(chat_fn=fake, model="sonnet", temperature=0.0)
    # build_messages is NotImplementedError until Task 8 — call parse_response directly.
    response = ValidatorResponse.model_validate_json(fake.content)
    assert isinstance(response.verdict, Pass)
    # Verify the agent was configured with JSON response_format.
    assert agent._response_format == {"type": "json_object"}


def test_validator_parse_response_pass() -> None:
    fake = _FakeChat(content='{"verdict":{"kind":"pass"}}')
    agent = ValidatorAgent(chat_fn=fake, model="m")
    result = agent.parse_response(fake.content, _stub_request())
    assert isinstance(result.verdict, Pass)


def test_validator_parse_response_fail_without_citation() -> None:
    text = (
        '{"verdict":{"kind":"fail",'
        '"category":"meta_break",'
        '"reason":"refused in-character",'
        '"citation":null}}'
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    result = agent.parse_response(text, _stub_request())
    assert isinstance(result.verdict, Fail)
    assert result.verdict.category == RejectionCategory.META_BREAK
    assert result.verdict.citation is None


def test_validator_parse_response_fail_with_citation() -> None:
    citation_payload = (
        '{"text":"Armor halves damage.",'
        '"book":"Core","page":197,"section":"SP",'
        '"chunk_type":"rules","score":0.88}'
    )
    text = (
        '{"verdict":{"kind":"fail",'
        '"category":"rule_contradiction",'
        '"reason":"armor does not halve damage",'
        f'"citation":{citation_payload}' + "}}"
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    result = agent.parse_response(text, _stub_request())
    assert isinstance(result.verdict, Fail)
    assert result.verdict.citation is not None
    assert result.verdict.citation.page == 197


def test_validator_rule_contradiction_without_citation_is_protocol_error() -> None:
    text = (
        '{"verdict":{"kind":"fail",'
        '"category":"rule_contradiction",'
        '"reason":"contradicts a rule",'
        '"citation":null}}'
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    with pytest.raises(ValidatorProtocolError):
        agent.parse_response(text, _stub_request())


def test_validator_malformed_json_is_protocol_error() -> None:
    agent = ValidatorAgent(chat_fn=_FakeChat(content="not json at all"), model="m")
    with pytest.raises(ValidatorProtocolError):
        agent.parse_response("not json at all", _stub_request())


def test_validator_missing_verdict_field_is_protocol_error() -> None:
    agent = ValidatorAgent(chat_fn=_FakeChat(content='{"not_a_verdict": true}'), model="m")
    with pytest.raises(ValidatorProtocolError):
        agent.parse_response('{"not_a_verdict": true}', _stub_request())


def test_validator_unknown_kind_discriminator_is_protocol_error() -> None:
    """Bonus: unknown 'kind' value should fail cleanly, not silently fall through."""
    text = '{"verdict":{"kind":"skip"}}'
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    with pytest.raises(ValidatorProtocolError):
        agent.parse_response(text, _stub_request())


def test_validator_build_messages_uses_system_prompt() -> None:
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(_stub_request())
    assert len(msgs) == 2
    assert msgs[0].role == "system"
    assert msgs[0].content == VALIDATOR_SYSTEM_PROMPT


def test_validator_build_messages_user_block_contains_all_context() -> None:
    citation = Citation(
        text="Armor halves damage from melee.",
        book="Core",
        page=197,
        section="SP",
        chunk_type="rules",
        score=0.88,
    )
    req = ValidatorRequest(
        scene_description="A ripperdoc waiting room.",
        player_input="I ask for the Kerenzikov.",
        dm_narration="The doc nods and hands you the chip.",
        rag_context=[citation],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert msgs[1].role == "user"
    assert "ripperdoc waiting room" in user
    assert "Kerenzikov" in user
    assert "The doc nods" in user
    assert "Core" in user
    assert "197" in user
    assert "Armor halves damage" in user


def test_validator_build_messages_handles_no_player_input() -> None:
    req = ValidatorRequest(
        scene_description="Scene open.",
        player_input=None,
        dm_narration="The neon flickers.",
        rag_context=[],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content.lower()
    assert "(none" in user or "no player" in user


def test_validator_build_messages_handles_empty_rag_context() -> None:
    req = ValidatorRequest(
        scene_description="Scene.",
        player_input=None,
        dm_narration="X.",
        rag_context=[],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content.lower()
    assert "(none" in user or "no rules" in user


# --- M6/C11: canon_contradiction category + canon_context field ----------


def test_canon_contradiction_category_in_enum() -> None:
    assert RejectionCategory.CANON_CONTRADICTION.value == "canon_contradiction"


def test_canon_contradiction_round_trips() -> None:
    text = (
        '{"verdict":{"kind":"fail",'
        '"category":"canon_contradiction",'
        '"reason":"DM said Maya has both arms but canon says she lost her left arm.",'
        '"citation":null}}'
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    result = agent.parse_response(text, _stub_request())
    assert isinstance(result.verdict, Fail)
    assert result.verdict.category == RejectionCategory.CANON_CONTRADICTION
    assert result.verdict.citation is None


def test_canon_contradiction_does_not_require_citation() -> None:
    """Citation-required guard must only fire for RULE_CONTRADICTION."""
    text = (
        '{"verdict":{"kind":"fail",'
        '"category":"canon_contradiction",'
        '"reason":"DM said Maya has both arms but canon says she lost her left arm.",'
        '"citation":null}}'
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    # Should NOT raise ValidatorProtocolError despite citation=None.
    result = agent.parse_response(text, _stub_request())
    assert isinstance(result.verdict, Fail)
    assert result.verdict.category == RejectionCategory.CANON_CONTRADICTION


def test_build_messages_renders_canon_context_when_present() -> None:
    canon = MemoryCitation(
        text="Maya lost her left arm in the 4th Corp War.",
        memory_type="semantic",
        chroma_id="sem_maya_arm",
        scene_id=5,
        turn_id_first=None,
        turn_id_last=None,
        subject="Maya Chen",
        created_at_iso="2026-04-19T12:00:00Z",
        score=0.95,
    )
    req = ValidatorRequest(
        scene_description="A ripperdoc clinic.",
        player_input="I greet Maya.",
        dm_narration="Maya waves you in with both hands.",
        rag_context=[],
        canon_context=[canon],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "ESTABLISHED CANON:" in user
    assert "Maya lost her left arm" in user


def test_build_messages_omits_canon_block_when_empty() -> None:
    req = ValidatorRequest(
        scene_description="A ripperdoc clinic.",
        player_input=None,
        dm_narration="The neon flickers.",
        rag_context=[],
        canon_context=[],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    msgs = agent.build_messages(req)
    user = msgs[1].content
    assert "ESTABLISHED CANON:" not in user
