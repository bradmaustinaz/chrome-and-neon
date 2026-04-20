"""Tests for chrome_and_neon.orchestrator.run_dm_turn."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import ValidatorAgent
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator.run_dm_turn import (
    DMTurnResult,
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
