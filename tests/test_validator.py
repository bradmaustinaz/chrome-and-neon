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
    r = ValidatorResponse.model_validate(
        {"reasoning": "Narration is consistent.", "verdict": {"kind": "pass"}}
    )
    assert isinstance(r.verdict, Pass)


def test_validator_response_discriminates_fail() -> None:
    r = ValidatorResponse.model_validate(
        {
            "reasoning": "Narration addresses the player as 'user'.",
            "verdict": {
                "kind": "fail",
                "category": "meta_break",
                "reason": "Addressed the player as user.",
                "citation": None,
            },
        }
    )
    assert isinstance(r.verdict, Fail)
    assert r.verdict.category == RejectionCategory.META_BREAK


def test_validator_response_requires_reasoning_field() -> None:
    """Validator must emit CoT `reasoning` BEFORE verdict.

    Prevents the drift we saw on m75-final where the LLM locked in
    `verdict=fail` then used `reason` as a CoT scratchpad and talked
    itself into 'actually the narration is consistent' -- producing a
    Fail verdict whose reason text said Pass.
    """
    with pytest.raises(ValidationError):
        ValidatorResponse.model_validate({"verdict": {"kind": "pass"}})


def test_validator_response_rejects_empty_reasoning() -> None:
    with pytest.raises(ValidationError):
        ValidatorResponse.model_validate({"reasoning": "", "verdict": {"kind": "pass"}})


def test_validator_response_accepts_per_category_consistency_clauses() -> None:
    """A legitimate Fail verdict whose reasoning includes a per-category
    'consistent with X' sub-clause must NOT be rejected.

    Surfaced by the M7.5 N brute-force run: the Sonnet validator often
    walks the rejection checklist category-by-category
    ('scene_contradiction: narration is consistent with this scene.')
    before concluding Fail on a different category (invented_outcome).
    The original N1 drift regex was too broad and rejected these
    legitimate structured analyses as protocol errors, killing 5% of
    real turns. Schema ordering (reasoning-before-verdict) already
    prevents the m75 drift pattern; the additional regex was
    belt-and-braces that cost more than it saved.
    """
    # Mirrors a real validator output from the brute-force run (F03).
    reasoning = (
        "(a) Claims: PC picks a lock with soft metallic sighs.\n"
        "(b) Checks:\n"
        "  meta_break: no break. consistent with character.\n"
        "  scene_contradiction: the scene says Zara stands watch; "
        "the narration is consistent with this.\n"
        "  canon_contradiction: Zara's pronouns used correctly, consistent with canon.\n"
        "  invented_outcome: the narration asserts the lock yields; this is "
        "a mechanical outcome without a check.\n"
        "(c) Conclusion: invented_outcome."
    )
    r = ValidatorResponse.model_validate(
        {
            "reasoning": reasoning,
            "verdict": {
                "kind": "fail",
                "category": "invented_outcome",
                "reason": "Asserted successful lock-pick without a check.",
                "citation": None,
            },
        }
    )
    assert isinstance(r.verdict, Fail)
    assert r.verdict.category == RejectionCategory.INVENTED_OUTCOME


def test_validator_response_drift_check_via_helper() -> None:
    """The m75-style drift pattern is detectable via `is_self_contradictory`,
    but the parse itself succeeds. Orchestrator decides how to handle it."""
    r = ValidatorResponse.model_validate(
        {
            "reasoning": "Re-evaluating: the narration is fully consistent with all canon.",
            "verdict": {
                "kind": "fail",
                "category": "canon_contradiction",
                "reason": "DM contradicted canon.",
                "citation": None,
            },
        }
    )
    # Parse succeeds (no exception). The drift pattern is reported via the
    # helper so the orchestrator can log + downgrade to Pass.
    assert r.is_self_contradictory()


def test_validator_response_not_self_contradictory_on_legit_pass() -> None:
    r = ValidatorResponse.model_validate(
        {"reasoning": "Narration is consistent with canon.", "verdict": {"kind": "pass"}}
    )
    assert not r.is_self_contradictory()


def test_validator_response_not_self_contradictory_on_legit_fail() -> None:
    r = ValidatorResponse.model_validate(
        {
            "reasoning": "scene_contradiction: consistent. invented_outcome: fail.",
            "verdict": {
                "kind": "fail",
                "category": "invented_outcome",
                "reason": "X",
                "citation": None,
            },
        }
    )
    assert not r.is_self_contradictory()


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
    fake = _FakeChat(content='{"reasoning":"ok","verdict":{"kind":"pass"}}')
    agent = ValidatorAgent(chat_fn=fake, model="sonnet", temperature=0.0)
    # build_messages is NotImplementedError until Task 8 — call parse_response directly.
    response = ValidatorResponse.model_validate_json(fake.content)
    assert isinstance(response.verdict, Pass)
    # Verify the agent was configured with JSON response_format.
    assert agent._response_format == {"type": "json_object"}


def test_validator_parse_response_pass() -> None:
    fake = _FakeChat(content='{"reasoning":"ok","verdict":{"kind":"pass"}}')
    agent = ValidatorAgent(chat_fn=fake, model="m")
    result = agent.parse_response(fake.content, _stub_request())
    assert isinstance(result.verdict, Pass)


def test_validator_parse_response_fail_without_citation() -> None:
    text = (
        '{"reasoning":"DM refused to play the scene.",'
        '"verdict":{"kind":"fail",'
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
        '{"reasoning":"DM states armor negates damage; rulebook says armor halves it.",'
        '"verdict":{"kind":"fail",'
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
        '{"reasoning":"contradicts a rule",'
        '"verdict":{"kind":"fail",'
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
        '{"reasoning":"DM narrates both arms; canon says left arm was lost.",'
        '"verdict":{"kind":"fail",'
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
        '{"reasoning":"DM narrates both arms; canon says left arm was lost.",'
        '"verdict":{"kind":"fail",'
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


# --- N1: validator reasoning discipline (CoT + player-input-isn't-canon +
#         self-consistency) --------------------------------------------------


def test_validator_prompt_requires_reasoning_before_verdict() -> None:
    """System prompt must instruct the LLM to emit reasoning BEFORE verdict.

    The schema order (reasoning first, verdict second) is load-bearing:
    the model commits to its verdict only after its reasoning is written,
    which prevents the drift seen on m75-final where `reason` was used as
    a CoT scratchpad and the verdict locked-in contradicted the conclusion.
    """
    prompt = VALIDATOR_SYSTEM_PROMPT.lower()
    assert "reasoning" in prompt, "prompt must name the reasoning field"
    # The prompt must establish temporal ordering -- reasoning precedes verdict.
    assert "before" in prompt and "verdict" in prompt, (
        "prompt must say reasoning is emitted before the verdict"
    )


def test_validator_prompt_player_input_is_not_canon() -> None:
    """The DM correctly contradicting a wrong player guess is not a violation.

    Prompt must explicitly say player input is context, not ground truth.
    Without this clause the validator over-rejects -- the m75-final smoke
    surfaced a rejection where the player guessed "Raven Microcybernetics"
    and the DM correctly narrated "Militech" from canon.
    """
    prompt = VALIDATOR_SYSTEM_PROMPT.lower()
    assert "player input" in prompt
    # The prompt must make clear that a correct contradiction is required,
    # not a violation. We check for the key phrase concept.
    assert (
        "not canon" in prompt
        or "not ground truth" in prompt
        or "is not canon" in prompt
        or "player input is context" in prompt
    ), "prompt must say player input is not canon / not ground truth"


def test_validator_prompt_self_consistency_rule() -> None:
    """Prompt must tell the LLM not to emit Fail when reasoning concludes Pass.

    Belt-and-braces for the `_SELF_CONTRADICTS_FAIL_RE` Pydantic guard --
    the prompt nudges the model toward consistent verdicts upstream.
    """
    prompt = VALIDATOR_SYSTEM_PROMPT.lower()
    assert "consistent" in prompt, "prompt must mention self-consistency"
    # Either a direct instruction ("if reasoning concludes ... emit Pass")
    # or an explicit ban on the drift pattern ("do not emit Fail while ...").
    assert (
        ("consistent" in prompt and "pass" in prompt)
        or ("do not emit fail" in prompt)
        or ("emit pass" in prompt)
    )


def test_validator_correct_contradiction_of_wrong_player_guess_passes() -> None:
    """Round-trip: a scripted Pass for a DM that correctly corrects the player.

    Scenario mirrors the m75-final incident:
    - Player: "Are you Raven Microcybernetics?"
    - Canon: NPC uses Militech cyberware.
    - DM narrates the correct brand (Militech), implicitly contradicting the guess.
    - Validator must emit Pass -- the correction IS the required behavior.

    The scripted JSON must include the required `reasoning` field and pass
    the self-consistency check (reasoning aligned with verdict).
    """
    text = (
        '{"reasoning":"Player guessed Raven; canon says Militech. DM'
        " correctly narrated the cyberware brand as Militech. Correcting"
        " an inaccurate player guess is required behavior, not a"
        ' violation.",'
        '"verdict":{"kind":"pass"}}'
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(content=text), model="m")
    result = agent.parse_response(text, _stub_request())
    assert isinstance(result.verdict, Pass)


def test_validator_system_prompt_has_inline_voice_rule() -> None:
    """Validator prompt must catch DM inline-voicing of seeded NPCs as
    meta_break. Fixes the M7 'DM can still voice seeded NPCs inline'
    non-goal -- the prompt now carries the enforcement the DM prompt
    can't rely on models consistently following.
    """
    prompt = VALIDATOR_SYSTEM_PROMPT.lower()
    assert "inline-voice" in prompt or "inline-voic" in prompt
    assert "seeded npc" in prompt
    assert "reported speech" in prompt or "paraphrase" in prompt


def test_build_messages_renders_seeded_npcs_when_set() -> None:
    """When `seeded_npcs` is non-empty, the user message must include a
    SEEDED NPCs block with slug + name pairs so the LLM can attribute
    quoted speech in DM narration."""
    req = ValidatorRequest(
        scene_description="Scene.",
        player_input=None,
        dm_narration="narration text",
        rag_context=[],
        seeded_npcs=[("maya", "Maya Luxembourg"), ("rex", "Rex Chen")],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    user = agent.build_messages(req)[1].content
    assert "SEEDED NPCs" in user
    assert "- maya" in user and "Maya Luxembourg" in user
    assert "- rex" in user and "Rex Chen" in user


def test_build_messages_omits_seeded_npcs_block_when_empty() -> None:
    """Fresh campaign or no-delegation-factory path: block must be absent."""
    req = ValidatorRequest(
        scene_description="Scene.",
        player_input=None,
        dm_narration="narration",
        rag_context=[],
    )
    agent = ValidatorAgent(chat_fn=_FakeChat(""), model="m")
    user = agent.build_messages(req)[1].content
    assert "SEEDED NPCs" not in user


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
