"""Tests for chrome_and_neon.orchestrator.run_dm_turn."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import RejectionCategory, ValidatorAgent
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


class _ScriptedChat:
    """ChatFn that returns a scripted sequence of completion strings."""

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
        content = self.contents.pop(0)
        return ChatResponse(content=content, model=model)


def _make_engine_and_scene(tmp_path: Path) -> tuple[Engine, int]:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    _, scene_id = ensure_open_session_and_scene(engine)
    return engine, scene_id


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
    engine, scene_id = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat(["The neon stutters."])
        val_chat = _ScriptedChat(['{"verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        result = run_dm_turn(
            request=DMRequest(scene_description="Open scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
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
            f'{{"verdict":{{"kind":"fail",'
            f'"category":"{category}","reason":"{reason}","citation":null}}}}'
        )
    return (
        f'{{"verdict":{{"kind":"fail",'
        f'"category":"{category}","reason":"{reason}",'
        f'"citation":{citation.model_dump_json()}' + "}}}"
    )


def test_run_dm_turn_pass_after_one_retry(tmp_path: Path) -> None:
    engine, scene_id = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat(["You hit for 7.", "The goon grunts."])
        val_chat = _ScriptedChat(
            [
                _fail_json("invented_outcome", "You asserted a hit without a roll."),
                '{"verdict":{"kind":"pass"}}',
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
    engine, scene_id = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat(["You hit.", "The goon grunts."])
        val_chat = _ScriptedChat(
            [
                _fail_json("invented_outcome", "Asserted a hit."),
                '{"verdict":{"kind":"pass"}}',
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
    engine, scene_id = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat(["a", "b", "c", "d"])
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
    engine, scene_id = _make_engine_and_scene(tmp_path)
    try:
        dm_chat = _ScriptedChat(["a", "b", "c", "d"])
        val_chat = _ScriptedChat(
            [
                _fail_json("meta_break", "r1"),
                _fail_json("meta_break", "r2"),
                _fail_json("meta_break", "r3"),
                '{"verdict":{"kind":"pass"}}',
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
    engine, scene_id = _make_engine_and_scene(tmp_path)
    try:
        # First DM call returns whitespace -> DMAgent.parse_response raises AgentError.
        # Orchestrator should record a MALFORMED attempt and retry.
        # Second DM call returns real content; validator passes.
        dm_chat = _ScriptedChat(["   ", "The rain falls."])
        val_chat = _ScriptedChat(['{"verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="m")
        validator = ValidatorAgent(chat_fn=val_chat, model="m")

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag_query,
            engine=engine,
            scene_id=scene_id,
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
