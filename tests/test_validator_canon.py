"""Integration test: DM contradicts canon, validator rejects, retry succeeds.

Exercises the full M6 canon-rejection loop end-to-end through the
orchestrator: scripted DM produces a narration that contradicts an
established semantic fact; scripted validator returns a
`canon_contradiction` Fail citing the contradicted canon; the
orchestrator records a ValidationAttempt and re-prompts; the scripted
DM's second narration passes.

This is the plan-specified integration test for C11 + D13.
"""

from __future__ import annotations

import json
from pathlib import Path

from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import ValidatorAgent
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator import run_dm_turn
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import ValidationAttempt
from chrome_and_neon.state.repo import create_campaign, ensure_open_session_and_scene


def _dm_json(narration: str) -> str:
    """DM JSON envelope helper (M7 D7)."""
    return json.dumps({"narration": narration, "delegated_lines": []})


class _ScriptedChat:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.messages_seen: list[list[ChatMessage]] = []

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        self.messages_seen.append(list(messages))
        return ChatResponse(content=self.contents.pop(0), model=model)


def _stub_rag_query(text: str, *, chunk_types: list[str], top_k: int) -> list[Citation]:
    return []


def test_dm_contradicting_canon_is_rejected_with_canon_contradiction(tmp_path: Path) -> None:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    session_id, scene_id = ensure_open_session_and_scene(engine)
    try:
        # One canonical fact the DM must not contradict.
        canon_fact = MemoryCitation(
            text="Maya lost her left arm in the 4th Corp War.",
            memory_type="semantic",
            chroma_id="sem_maya_arm_v1",
            scene_id=None,
            turn_id_first=None,
            turn_id_last=None,
            subject="Maya Chen",
            created_at_iso="2026-03-01T12:00:00+00:00",
            score=0.95,
        )

        def memory_query(
            text: str, *, top_k: int
        ) -> tuple[list[MemoryCitation], list[MemoryCitation]]:
            return [], [canon_fact]

        # DM: first attempt contradicts canon; second attempt is clean.
        dm_chat = _ScriptedChat(
            [
                _dm_json("Maya cracks her knuckles with both hands as she steps forward."),
                _dm_json("Maya's chrome arm clicks as she steps forward."),
            ]
        )
        # Validator: first attempt -> fail (canon_contradiction). Second -> pass.
        val_chat = _ScriptedChat(
            [
                (
                    '{"reasoning":"DM narrates both hands; canon says left arm was lost.",'
                    '"verdict":{"kind":"fail","category":"canon_contradiction",'
                    '"reason":"DM said Maya has both hands but canon says she lost her left arm '
                    'in the 4th Corp War.","citation":null}}'
                ),
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )

        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        result = run_dm_turn(
            request=DMRequest(scene_description="A rainy Night City alley. Maya waits."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug="neon-dreams",
            max_retries=3,
            memory_query=memory_query,
        )

        # Second attempt passed, so attempts == 2.
        assert result.attempts == 2
        assert result.narration == "Maya's chrome arm clicks as she steps forward."

        # The rejected first attempt is recorded with category canon_contradiction.
        with SASession(engine) as db:
            attempts = list(db.scalars(select(ValidationAttempt).order_by(ValidationAttempt.id)))
        assert len(attempts) == 1
        assert attempts[0].category == "canon_contradiction"
        assert "left arm" in attempts[0].reason
        # canon_contradiction doesn't require a citation — all three citation
        # columns stay null.
        assert attempts[0].citation_book is None
        assert attempts[0].citation_page is None
        assert attempts[0].citation_section is None
        # On final pass the ValidationAttempt gets its turn_id backfilled.
        assert attempts[0].turn_id == result.turn_id

        # The validator saw the canon in its second call as well — canon_ctx
        # is stable across retries.
        assert len(val_chat.messages_seen) == 2
        for messages in val_chat.messages_seen:
            user_content = messages[-1].content
            assert "ESTABLISHED CANON:" in user_content
            assert "Maya lost her left arm" in user_content

        # The DM saw the canon in both attempts (canon is hoisted before the
        # retry loop — attempt 2 sees it embedded in the prior prompt history).
        assert len(dm_chat.messages_seen) == 2
        first_dm_user = dm_chat.messages_seen[0][-1].content
        assert "ESTABLISHED CANON:" in first_dm_user
        assert "Maya lost her left arm" in first_dm_user

        # The retry directive for canon_contradiction should reference canon,
        # not "cited rule" (which is the rule_contradiction phrasing).
        second_attempt_history = dm_chat.messages_seen[1]
        retry_directive = second_attempt_history[-1].content
        assert "canon" in retry_directive.lower()
        assert "left arm" in retry_directive  # reason-text made it through
    finally:
        engine.dispose()
