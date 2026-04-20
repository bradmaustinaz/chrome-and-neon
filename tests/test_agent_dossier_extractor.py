"""Tests for the dossier_extractor agent (M7.5 C)."""

from __future__ import annotations

import json

import pytest

from chrome_and_neon.agents.dossier_extractor import (
    DOSSIER_EXTRACTOR_SYSTEM_PROMPT,
    DossierExtractorAgent,
    DossierExtractorProtocolError,
    DossierExtractRequest,
    DossierExtractResponse,
)
from chrome_and_neon.openrouter import ChatMessage, ChatResponse


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content
        self.response_format_seen: dict[str, object] | None = None
        self.messages_seen: list[ChatMessage] | None = None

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
        self.messages_seen = list(messages)
        return ChatResponse(content=self.content, model=model)


def _stub_facts_json(facts: list[dict]) -> str:
    return json.dumps({"facts": facts})


def _maya_request() -> DossierExtractRequest:
    return DossierExtractRequest(
        npc_slug="maya",
        npc_name="Maya Luxembourg",
        npc_role="fixer",
        pronouns="she/her",
        dossier_text=(
            "Maya runs a fixer shop out of The Afterlife. Her left arm is a "
            "Militech cyberarm, lost the original in the 4th Corp War."
        ),
    )


# ---------------------------------------------------------------------------
# Schema + build_messages
# ---------------------------------------------------------------------------


def test_request_requires_all_fields() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DossierExtractRequest(
            npc_slug="maya",
            npc_name="Maya",
            npc_role="fixer",
            # pronouns + dossier_text missing
        )


def test_system_prompt_documents_json_output_and_fact_categories() -> None:
    assert "facts" in DOSSIER_EXTRACTOR_SYSTEM_PROMPT
    # The six fact_category values must be spelled out so the extractor
    # can only emit legal taxonomy values.
    for cat in ("npc", "location", "faction", "favor", "event", "item", "other"):
        assert cat in DOSSIER_EXTRACTOR_SYSTEM_PROMPT


def test_system_prompt_excludes_mannerisms_and_slang_from_canon() -> None:
    """M7.5 K: the extractor must emit identity-level facts only, not
    mannerisms/speech patterns/attitudes. This is what prevents the
    validator from rejecting Maya saying 'choom' because Rex's dossier
    happened to mention he uses it (found in deep-m7-v2 smoke)."""
    p = DOSSIER_EXTRACTOR_SYSTEM_PROMPT.lower()
    # Prompt must name "choom" / "preem" as the worked example of what
    # NOT to extract -- slang is universal NC vocabulary.
    assert "choom" in p or "slang" in p
    # Must distinguish performance from identity.
    assert "performance" in p or "mannerism" in p
    # Must name speech patterns / attitudes / mannerisms as the exclusion
    # class.
    assert "speech" in p or "voice" in p
    assert "attitude" in p or "mood" in p or "tone" in p


def test_build_messages_passes_all_fields_into_user_content() -> None:
    chat = _FakeChat(_stub_facts_json([]))
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    agent.invoke(_maya_request())
    user = chat.messages_seen[1].content  # type: ignore[index]
    assert "maya" in user  # slug
    assert "Maya Luxembourg" in user  # name
    assert "fixer" in user  # role
    assert "she/her" in user  # pronouns
    assert "4th Corp War" in user  # dossier substring


def test_uses_json_response_format_and_zero_temperature() -> None:
    chat = _FakeChat(_stub_facts_json([]))
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    agent.invoke(_maya_request())
    assert chat.response_format_seen == {"type": "json_object"}
    assert agent.temperature == 0.0


# ---------------------------------------------------------------------------
# parse_response — happy + edge cases
# ---------------------------------------------------------------------------


def test_parse_happy_multiple_facts() -> None:
    payload = _stub_facts_json(
        [
            {
                "fact_text": "Maya Luxembourg uses she/her pronouns.",
                "subject": "Maya Luxembourg",
                "fact_category": "npc",
                "supersedes_ids": [],
            },
            {
                "fact_text": "Maya Luxembourg's left arm is a Militech cyberarm.",
                "subject": "Maya Luxembourg",
                "fact_category": "npc",
                "supersedes_ids": [],
            },
        ]
    )
    chat = _FakeChat(payload)
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    resp = agent.invoke(_maya_request())
    assert isinstance(resp, DossierExtractResponse)
    assert len(resp.facts) == 2
    assert resp.facts[0].subject == "Maya Luxembourg"
    assert resp.facts[0].fact_category == "npc"
    assert "she/her" in resp.facts[0].fact_text
    assert "Militech" in resp.facts[1].fact_text


def test_parse_empty_facts_is_valid() -> None:
    """An NPC with a trivial dossier may legitimately yield zero facts."""
    chat = _FakeChat(_stub_facts_json([]))
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    resp = agent.invoke(_maya_request())
    assert resp.facts == []


def test_parse_rejects_malformed_json() -> None:
    chat = _FakeChat("this is not JSON at all")
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    with pytest.raises(DossierExtractorProtocolError):
        agent.invoke(_maya_request())


def test_parse_rejects_wrong_shape() -> None:
    # Missing `facts` key.
    chat = _FakeChat('{"wrong_key": []}')
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    with pytest.raises(DossierExtractorProtocolError):
        agent.invoke(_maya_request())


def test_parse_rejects_invalid_fact_category() -> None:
    payload = _stub_facts_json(
        [
            {
                "fact_text": "x",
                "subject": "Maya",
                "fact_category": "invalid_category",
                "supersedes_ids": [],
            }
        ]
    )
    chat = _FakeChat(payload)
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    with pytest.raises(DossierExtractorProtocolError):
        agent.invoke(_maya_request())


def test_parse_strips_json_fences() -> None:
    """Same JSON-fence tolerance the other agents use."""
    fenced = "```json\n" + _stub_facts_json([]) + "\n```"
    chat = _FakeChat(fenced)
    agent = DossierExtractorAgent(chat_fn=chat, model="m")
    resp = agent.invoke(_maya_request())
    assert resp.facts == []
