"""Tests for chrome_and_neon.orchestrator.run_dm_turn."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import (
    RejectionCategory,
    ValidatorAgent,
    ValidatorRequest,
)
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator.run_dm_turn import (
    DMTurnResult,
    ValidatorExhaustedError,
    run_dm_turn,
)
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Turn, ValidationAttempt
from chrome_and_neon.state.repo import create_campaign, ensure_open_session_and_scene


def _dm_json(narration: str, delegated_lines: list[dict] | None = None) -> str:
    """DM JSON envelope helper for scripted chat fakes (M7 D7)."""
    return json.dumps({"narration": narration, "delegated_lines": delegated_lines or []})


# NOTE: `from chrome_and_neon.orchestrator import run_dm_turn as mod` returns
# the function (not the module), because `orchestrator/__init__.py` re-exports
# the `run_dm_turn` function under the same name and shadows the submodule at
# the package-attribute level. To patch module-level names we grab the real
# module object from `sys.modules`, which the import system populated before
# the __init__ shadowing happened.
_run_dm_turn_module = sys.modules["chrome_and_neon.orchestrator.run_dm_turn"]


# ---------------------------------------------------------------------------
# _select_relevant_npcs (M7.5 N+ presence filter)
# ---------------------------------------------------------------------------


def test_select_relevant_npcs_returns_all_when_under_limit() -> None:
    """No filtering when the active roster fits inside the limit."""
    from chrome_and_neon.orchestrator.run_dm_turn import _select_relevant_npcs
    from chrome_and_neon.state.models import NPC

    roster = [
        NPC(slug=s, name=s.title(), role="fixer", pronouns="she/her", dossier_text="x")
        for s in ("alice", "bob", "carol")
    ]
    result = _select_relevant_npcs(
        roster, scene_description="empty scene.", player_input=None, limit=20
    )
    assert result == roster


def test_select_relevant_npcs_none_limit_returns_all() -> None:
    from chrome_and_neon.orchestrator.run_dm_turn import _select_relevant_npcs
    from chrome_and_neon.state.models import NPC

    roster = [
        NPC(slug=s, name=s.title(), role="fixer", pronouns="she/her", dossier_text="x")
        for s in ("alice", "bob", "carol")
    ]
    result = _select_relevant_npcs(roster, scene_description="x", player_input=None, limit=None)
    assert result == roster


def test_select_relevant_npcs_name_match_wins(tmp_path: Path) -> None:
    """When over limit, NPCs whose names appear in scene/player text rank
    above those that don't. Tiebreaker alphabetical by slug."""
    from chrome_and_neon.orchestrator.run_dm_turn import _select_relevant_npcs
    from chrome_and_neon.state.models import NPC

    roster = [
        NPC(slug=s, name=s.title(), role="fixer", pronouns="she/her", dossier_text="x")
        for s in ("alice", "bob", "carol", "dave", "eve")
    ]
    # Only Bob and Dave show up in the scene -- they should rank first.
    result = _select_relevant_npcs(
        roster,
        scene_description="Bob leans against the wall as Dave walks in.",
        player_input=None,
        limit=3,
    )
    top_slugs = [n.slug for n in result]
    assert "bob" in top_slugs[:2]
    assert "dave" in top_slugs[:2]


def test_select_relevant_npcs_player_input_also_scores() -> None:
    """Player input contributes to scoring -- asking about a specific NPC
    should pull them into context even if the scene description didn't."""
    from chrome_and_neon.orchestrator.run_dm_turn import _select_relevant_npcs
    from chrome_and_neon.state.models import NPC

    roster = [
        NPC(slug=s, name=s.title(), role="fixer", pronouns="she/her", dossier_text="x")
        for s in ("alice", "bob", "carol", "dave", "eve")
    ]
    result = _select_relevant_npcs(
        roster,
        scene_description="A quiet alley.",
        player_input="Has anyone seen Carol lately?",
        limit=2,
    )
    assert result[0].slug == "carol"


def test_select_relevant_npcs_alphabetical_tiebreaker() -> None:
    """When every NPC scores zero (no matches), alphabetical order wins."""
    from chrome_and_neon.orchestrator.run_dm_turn import _select_relevant_npcs
    from chrome_and_neon.state.models import NPC

    roster = [
        NPC(slug=s, name=s.title(), role="fixer", pronouns="she/her", dossier_text="x")
        for s in ("zeta", "alpha", "mike", "bravo", "omega")
    ]
    result = _select_relevant_npcs(
        roster,
        scene_description="Neon flickers on wet pavement.",
        player_input=None,
        limit=3,
    )
    assert [n.slug for n in result] == ["alpha", "bravo", "mike"]


def test_select_relevant_npcs_slug_match_half_weight() -> None:
    """Slug matches score positive but less than name matches."""
    from chrome_and_neon.orchestrator.run_dm_turn import _select_relevant_npcs
    from chrome_and_neon.state.models import NPC

    # One NPC's slug appears in scene; another's name appears.
    roster = [
        NPC(
            slug="alpha",
            name="Alpha Person",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        ),
        NPC(
            slug="beta",
            name="Beta Person",
            role="fixer",
            pronouns="he/him",
            dossier_text="x",
        ),
        NPC(
            slug="carol",
            name="Carol",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        ),
    ]
    # Name "Carol" matches (+3); slug "alpha" matches (+2); beta matches nothing (0).
    result = _select_relevant_npcs(
        roster,
        scene_description="Carol walks past the alpha block.",
        player_input=None,
        limit=2,
    )
    # carol (3) should rank first, alpha (2) second.
    assert [n.slug for n in result] == ["carol", "alpha"]


class _ScriptedChat:
    """ChatFn that returns a scripted sequence of completion strings.

    When `usage` is set, overrides default (0, 0, None) token/finish values;
    callers that want real-looking token counts pass a list of (prompt,
    completion, finish) triples aligned 1:1 with `contents`.
    """

    def __init__(
        self,
        contents: list[str],
        usage: list[tuple[int, int, str | None]] | None = None,
    ) -> None:
        self.contents = list(contents)
        self.usage = list(usage) if usage is not None else None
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
        content = self.contents.pop(0)
        if self.usage is not None:
            prompt_tokens, completion_tokens, finish_reason = self.usage.pop(0)
            return ChatResponse(
                content=content,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason,
            )
        return ChatResponse(content=content, model=model)


def _make_engine_and_scene(tmp_path: Path) -> tuple[Engine, int, int, str]:
    """Create a campaign and return (engine, session_id, scene_id, slug)."""
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    session_id, scene_id = ensure_open_session_and_scene(engine)
    return engine, session_id, scene_id, "neon-dreams"


def _stub_rag_query(text: str, *, chunk_types: list[str], top_k: int) -> list[Citation]:
    return [
        Citation(
            text="Rules excerpt.",
            book="Core",
            page=1,
            section="Intro",
            chunk_type="rules",
            score=0.9,
        )
    ]


def test_run_dm_turn_pass_first_try_writes_turn_no_attempts(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("The neon stutters.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        result = run_dm_turn(
            request=DMRequest(scene_description="Open scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        assert isinstance(result, DMTurnResult)
        assert result.narration == "The neon stutters."
        assert result.attempts == 1
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(db.scalars(select(ValidationAttempt)))
        assert len(turns) == 1
        assert turns[0].narration == "The neon stutters."
        assert result.turn_id == turns[0].id
        assert attempts == []
    finally:
        engine.dispose()


def _fail_json(category: str, reason: str, citation: Citation | None = None) -> str:
    if citation is None:
        return (
            f'{{"reasoning":"{reason}",'
            f'"verdict":{{"kind":"fail",'
            f'"category":"{category}","reason":"{reason}","citation":null}}}}'
        )
    return (
        f'{{"reasoning":"{reason}",'
        f'"verdict":{{"kind":"fail",'
        f'"category":"{category}","reason":"{reason}",'
        f'"citation":{citation.model_dump_json()}' + "}}}"
    )


def test_run_dm_turn_pass_after_one_retry(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("You hit for 7."), _dm_json("The goon grunts.")])
        val_chat = _ScriptedChat(
            [
                _fail_json("invented_outcome", "You asserted a hit without a roll."),
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        result = run_dm_turn(
            request=DMRequest(scene_description="Alley fight."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        assert result.attempts == 2
        assert result.narration == "The goon grunts."
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(db.scalars(select(ValidationAttempt)))
        assert len(turns) == 1
        assert len(attempts) == 1
        assert attempts[0].turn_id == turns[0].id
        assert attempts[0].attempt_ordinal == 1
        assert attempts[0].category == "invented_outcome"
        assert attempts[0].rejected_narration == "You hit for 7."
    finally:
        engine.dispose()


def test_run_dm_turn_retry_history_contains_prior_narration_and_rejection(
    tmp_path: Path,
) -> None:
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("You hit."), _dm_json("The goon grunts.")])
        val_chat = _ScriptedChat(
            [
                _fail_json("invented_outcome", "Asserted a hit."),
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        run_dm_turn(
            request=DMRequest(scene_description="Alley fight."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        # Second DM call must be multi-turn with assistant(first-narration)
        # and a trailing user message containing the rejection category + reason.
        first_call_msgs = dm_chat.messages_seen[0]
        second_call_msgs = dm_chat.messages_seen[1]
        assert len(first_call_msgs) == 2
        assert len(second_call_msgs) >= 4
        assert second_call_msgs[0].role == "system"
        assert second_call_msgs[1].role == "user"
        assert second_call_msgs[2].role == "assistant"
        assert second_call_msgs[2].content == "You hit."
        assert second_call_msgs[3].role == "user"
        assert "invented_outcome" in second_call_msgs[3].content
        assert "Asserted a hit" in second_call_msgs[3].content
    finally:
        engine.dispose()


def test_run_dm_turn_exhaustion_raises_and_orphans_attempts(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("a"), _dm_json("b"), _dm_json("c"), _dm_json("d")])
        val_chat = _ScriptedChat([_fail_json("meta_break", f"r{i}") for i in range(4)])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        with pytest.raises(ValidatorExhaustedError) as excinfo:
            run_dm_turn(
                request=DMRequest(scene_description="Scene."),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag_query,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
            )

        err = excinfo.value
        assert err.attempt_count == 4
        assert err.last_fail.category == RejectionCategory.META_BREAK
        assert err.last_fail.reason == "r3"

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(
                db.scalars(select(ValidationAttempt).order_by(ValidationAttempt.attempt_ordinal))
            )
        assert turns == []
        assert len(attempts) == 4
        for a in attempts:
            assert a.turn_id is None
        assert [a.attempt_ordinal for a in attempts] == [1, 2, 3, 4]
        assert [a.rejected_narration for a in attempts] == ["a", "b", "c", "d"]
    finally:
        engine.dispose()


def test_run_dm_turn_pass_after_three_retries_backfills_all(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("a"), _dm_json("b"), _dm_json("c"), _dm_json("d")])
        val_chat = _ScriptedChat(
            [
                _fail_json("meta_break", "r1"),
                _fail_json("meta_break", "r2"),
                _fail_json("meta_break", "r3"),
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        assert result.attempts == 4
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(
                db.scalars(select(ValidationAttempt).order_by(ValidationAttempt.attempt_ordinal))
            )
        assert len(turns) == 1
        assert len(attempts) == 3
        for a in attempts:
            assert a.turn_id == turns[0].id
    finally:
        engine.dispose()


def test_run_dm_turn_dm_empty_triggers_malformed_retry(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        # First DM call returns whitespace -> DMAgent.parse_response raises AgentError.
        # Orchestrator should record a MALFORMED attempt and retry.
        # Second DM call returns real content; validator passes.
        # First DM call returns whitespace -> DMAgent.parse_response raises
        # DMProtocolError (subclass of AgentError). Orchestrator records a
        # MALFORMED attempt and retries. Second DM emits a valid JSON envelope.
        dm_chat = _ScriptedChat(["   ", _dm_json("The rain falls.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        assert result.attempts == 2
        assert result.narration == "The rain falls."
        with SASession(engine) as db:
            attempts = list(db.scalars(select(ValidationAttempt)))
        assert len(attempts) == 1
        assert attempts[0].category == "malformed"
        assert attempts[0].rejected_narration.strip() == ""
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# D13 — memory integration tests
# ---------------------------------------------------------------------------


def _mk_citation(
    text: str,
    *,
    memory_type: str,
    scene_id: int | None = 1,
    subject: str | None = None,
) -> MemoryCitation:
    return MemoryCitation(
        text=text,
        memory_type=memory_type,
        chroma_id=f"fake-{memory_type}-{hash(text) & 0xFFFF:04x}",
        scene_id=scene_id,
        turn_id_first=None,
        turn_id_last=None,
        subject=subject,
        created_at_iso="2026-01-01T00:00:00+00:00",
        score=0.9,
    )


def test_run_dm_turn_accepts_memory_query_and_injects_context(tmp_path: Path) -> None:
    """When `memory_query` is supplied, the DM sees episodic+semantic in the user block."""
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("The alley narrows.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        ep_fact = _mk_citation("Earlier, rain began.", memory_type="episodic")
        sem_fact = _mk_citation("Maya owes the PC a favor.", memory_type="semantic")

        seed_seen: list[str] = []

        def mem_query(
            text: str, *, top_k: int
        ) -> tuple[list[MemoryCitation], list[MemoryCitation]]:
            seed_seen.append(text)
            return [ep_fact], [sem_fact]

        run_dm_turn(
            request=DMRequest(
                scene_description="An alley in Heywood.",
                player_input="I check the corner.",
            ),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
            memory_query=mem_query,
        )

        # Memory query happened ONCE per turn, with combined seed.
        assert len(seed_seen) == 1
        assert "An alley in Heywood." in seed_seen[0]
        assert "I check the corner." in seed_seen[0]

        # DM's first user message should contain both memory items.
        first_user_msg = dm_chat.messages_seen[0][1].content
        assert "ESTABLISHED CANON:" in first_user_msg
        assert "Earlier, rain began." in first_user_msg
        assert "Maya owes the PC a favor." in first_user_msg
        assert "[episodic]" in first_user_msg
        assert "[semantic]" in first_user_msg
    finally:
        engine.dispose()


def test_run_dm_turn_passes_canon_context_to_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validator receives semantic-only canon, NOT the combined episodic+semantic."""
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("The alley narrows.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        ep_fact = _mk_citation("Earlier, rain began.", memory_type="episodic")
        sem_fact_a = _mk_citation("Maya owes the PC a favor.", memory_type="semantic")
        sem_fact_b = _mk_citation("The Watson district is hostile.", memory_type="semantic")

        def mem_query(
            text: str, *, top_k: int
        ) -> tuple[list[MemoryCitation], list[MemoryCitation]]:
            return [ep_fact], [sem_fact_a, sem_fact_b]

        # Spy on ValidatorRequest construction by monkeypatching build_messages.
        # Post-L2 (M7.5 N) the orchestrator calls chat_fn directly rather than
        # invoke(), but build_messages is still the single place the request
        # passes through -- so it's the right spy point.
        captured: list[ValidatorRequest] = []
        original_build_messages = validator.build_messages

        def spy_build_messages(req: ValidatorRequest) -> Any:
            captured.append(req)
            return original_build_messages(req)

        monkeypatch.setattr(validator, "build_messages", spy_build_messages)

        run_dm_turn(
            request=DMRequest(scene_description="Heywood alley."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
            memory_query=mem_query,
        )

        assert len(captured) == 1
        canon_texts = [c.text for c in captured[0].canon_context]
        assert canon_texts == [
            "Maya owes the PC a favor.",
            "The Watson district is hostile.",
        ]
        # Episodic NOT leaking into validator's canon scope.
        assert "Earlier, rain began." not in canon_texts
    finally:
        engine.dispose()


def test_run_dm_turn_calls_summarizer_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When summarizer deps are present, maybe_summarize_scene is called post-pass."""
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("A beat.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        # Spy on maybe_summarize_scene where run_dm_turn looks it up.
        calls: list[dict[str, Any]] = []

        def spy_maybe(**kwargs: Any) -> None:
            calls.append(kwargs)
            return None

        monkeypatch.setattr(_run_dm_turn_module, "maybe_summarize_scene", spy_maybe)

        # Cheap sentinel deps — run_dm_turn just passes them through.
        sentinel_summarizer = object()
        sentinel_store = object()
        sentinel_embedder = object()

        run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
            summarizer_agent=sentinel_summarizer,  # type: ignore[arg-type]
            memory_store=sentinel_store,  # type: ignore[arg-type]
            embedder=sentinel_embedder,  # type: ignore[arg-type]
            summarize_threshold=123,
        )

        assert len(calls) == 1
        assert calls[0]["campaign_slug"] == slug
        assert calls[0]["session_id"] == session_id
        assert calls[0]["scene_id"] == scene_id
        assert calls[0]["scene_description"] == "Scene."
        assert calls[0]["threshold"] == 123
        assert calls[0]["summarizer_agent"] is sentinel_summarizer
        assert calls[0]["memory_store"] is sentinel_store
        assert calls[0]["embedder"] is sentinel_embedder
    finally:
        engine.dispose()


def test_run_dm_turn_skips_summarizer_when_not_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without all three summarizer deps, maybe_summarize_scene is NOT called."""
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("A beat.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        calls: list[dict[str, Any]] = []

        def spy_maybe(**kwargs: Any) -> None:
            calls.append(kwargs)

        monkeypatch.setattr(_run_dm_turn_module, "maybe_summarize_scene", spy_maybe)

        run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
            # summarizer_agent / memory_store / embedder all default None
        )

        assert calls == []
    finally:
        engine.dispose()


def test_run_dm_turn_records_turn_with_real_token_counts(tmp_path: Path) -> None:
    """record_turn gets real prompt/completion token counts from raw_response."""
    engine, session_id, scene_id, slug = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat(
            [_dm_json("A beat.")],
            usage=[(100, 200, "stop")],
        )
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        with SASession(engine) as db:
            turn = next(iter(db.scalars(select(Turn))))
        assert turn.prompt_tokens == 100
        assert turn.completion_tokens == 200
        assert turn.finish_reason == "stop"
    finally:
        engine.dispose()
