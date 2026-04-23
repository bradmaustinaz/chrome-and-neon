"""Tests for validator NPC-mode extension (M7 C6)."""

from __future__ import annotations

from chrome_and_neon.agents.validator import (
    VALIDATOR_SYSTEM_PROMPT,
    ValidatorAgent,
    ValidatorRequest,
)


def _dummy_chat_fn(**_: object) -> object:
    raise RuntimeError("not called in build_messages-only tests")


def _agent() -> ValidatorAgent:
    return ValidatorAgent(
        chat_fn=_dummy_chat_fn,  # type: ignore[arg-type]
        model="anthropic/claude-sonnet-4-6",
    )


def test_system_prompt_contains_npc_mode_paragraph() -> None:
    assert "NPC MODE" in VALIDATOR_SYSTEM_PROMPT
    # Must instruct that NPC memory counts as canon in npc mode.
    assert "speaker_mode" in VALIDATOR_SYSTEM_PROMPT.lower() or "npc" in VALIDATOR_SYSTEM_PROMPT


def test_system_prompt_names_pronoun_and_dossier_drift_as_canon_contradiction() -> None:
    """M7.5 H: the validator must explicitly call out pronoun mismatches and
    contradicted NPC canon facts (which now include dossier-derived facts)
    as canon_contradiction rejections."""
    p = VALIDATOR_SYSTEM_PROMPT.lower()
    assert "pronoun" in p
    assert "dossier" in p or "seeded npc" in p


def test_speaker_mode_default_is_dm() -> None:
    req = ValidatorRequest(
        scene_description="An alley.",
        player_input="hi",
        dm_narration="...",
        rag_context=[],
    )
    assert req.speaker_mode == "dm"
    assert req.speaker_npc_slug is None


def test_build_messages_renders_dm_speaker_mode() -> None:
    req = ValidatorRequest(
        scene_description="An alley.",
        player_input="hi",
        dm_narration="...",
        rag_context=[],
    )
    msgs = _agent().build_messages(req)
    user_content = msgs[1].content
    assert user_content.startswith("SPEAKER MODE: dm")


def test_build_messages_renders_npc_speaker_mode_with_slug() -> None:
    req = ValidatorRequest(
        scene_description="An alley.",
        player_input="hi",
        dm_narration="'Took you long enough.'",
        rag_context=[],
        speaker_mode="npc",
        speaker_npc_slug="maya",
    )
    msgs = _agent().build_messages(req)
    user_content = msgs[1].content
    assert user_content.startswith("SPEAKER MODE: npc (maya)")


def test_build_messages_npc_mode_without_slug_raises() -> None:
    """speaker_mode=npc requires speaker_npc_slug; contradictory request
    should be rejected early so the validator never sees a half-state."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ValidatorRequest(
            scene_description="x",
            player_input=None,
            dm_narration="y",
            rag_context=[],
            speaker_mode="npc",
            # speaker_npc_slug omitted — should fail validation
        )
