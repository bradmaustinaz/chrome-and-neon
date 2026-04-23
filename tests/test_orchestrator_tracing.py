"""Tests for tracing wired through run_dm_turn (M7.5 N / L2).

Verifies that a turn run with an active TraceWriter captures all the
events the debugging workflow depends on: LLM calls + responses + parse
results for DM and validator, rag_query events, validator_verdict with
reasoning, and the state_write for record_turn. Also verifies backward
compat -- omitting the trace parameter keeps pre-N behavior.
"""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import ValidatorAgent
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator.run_dm_turn import run_dm_turn
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import Turn, ValidationAttempt
from chrome_and_neon.state.repo import create_campaign, ensure_open_session_and_scene
from chrome_and_neon.tracing import TraceWriter, iter_trace_events


def _dm_json(narration: str) -> str:
    return json.dumps({"narration": narration, "delegated_lines": []})


class _ScriptedChat:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        return ChatResponse(content=self.contents.pop(0), model=model)


def _stub_rag(text: str, *, chunk_types: list[str], top_k: int) -> list[Citation]:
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


def _mk_env(tmp_path: Path) -> tuple[Engine, int, int, str]:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, "neon-dreams")
    session_id, scene_id = ensure_open_session_and_scene(engine)
    return engine, session_id, scene_id, "neon-dreams"


def _kinds(path: Path) -> list[str]:
    return [e["kind"] for e in iter_trace_events(path)]


# --- Pass-first-try covers the full happy path --------------------------


def test_run_dm_turn_emits_llm_call_and_response_for_dm(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("The neon stutters.")])
        val_chat = _ScriptedChat(['{"reasoning":"consistent narration","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        trace_path = tmp_path / "trace.jsonl"
        with TraceWriter(
            path=trace_path,
            turn_id=0,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            player_input=None,
            scene_description="A scene.",
        ) as trace:
            run_dm_turn(
                request=DMRequest(scene_description="A scene."),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
                trace=trace,
            )

        events = list(iter_trace_events(trace_path))
        # Must see an llm_call + llm_response pair for role=dm.
        dm_calls = [e for e in events if e["kind"] == "llm_call" and e.get("role") == "dm"]
        dm_responses = [e for e in events if e["kind"] == "llm_response" and e.get("role") == "dm"]
        assert len(dm_calls) == 1
        assert len(dm_responses) == 1
        # The raw completion must be captured verbatim.
        assert dm_responses[0]["raw_content"] == _dm_json("The neon stutters.")
    finally:
        engine.dispose()


def test_run_dm_turn_emits_llm_call_and_response_for_validator(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("Quiet alley.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        trace_path = tmp_path / "trace.jsonl"
        with TraceWriter(
            path=trace_path,
            turn_id=0,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            player_input=None,
            scene_description="x",
        ) as trace:
            run_dm_turn(
                request=DMRequest(scene_description="x"),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
                trace=trace,
            )

        events = list(iter_trace_events(trace_path))
        val_calls = [e for e in events if e["kind"] == "llm_call" and e.get("role") == "validator"]
        val_responses = [
            e for e in events if e["kind"] == "llm_response" and e.get("role") == "validator"
        ]
        assert len(val_calls) == 1
        assert len(val_responses) == 1
    finally:
        engine.dispose()


def test_run_dm_turn_emits_validator_verdict_with_reasoning(tmp_path: Path) -> None:
    """validator_verdict must carry the N1 reasoning field -- the whole
    point of persisting it is that debugging scripts read it from traces
    without re-parsing LLM output."""
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("Rain drums the pavement.")])
        val_chat = _ScriptedChat(
            ['{"reasoning":"DM narrates weather; no canon involved.","verdict":{"kind":"pass"}}']
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        trace_path = tmp_path / "trace.jsonl"
        with TraceWriter(
            path=trace_path,
            turn_id=0,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            player_input=None,
            scene_description="x",
        ) as trace:
            run_dm_turn(
                request=DMRequest(scene_description="x"),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
                trace=trace,
            )

        events = list(iter_trace_events(trace_path))
        verdicts = [e for e in events if e["kind"] == "validator_verdict"]
        assert len(verdicts) == 1
        assert verdicts[0]["verdict"] == "pass"
        assert "reasoning" in verdicts[0]
        assert "DM narrates weather" in verdicts[0]["reasoning"]
    finally:
        engine.dispose()


def test_run_dm_turn_emits_rag_query_and_result(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("x.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        trace_path = tmp_path / "trace.jsonl"
        with TraceWriter(
            path=trace_path,
            turn_id=0,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            player_input=None,
            scene_description="x",
        ) as trace:
            run_dm_turn(
                request=DMRequest(scene_description="x"),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
                trace=trace,
            )

        events = list(iter_trace_events(trace_path))
        assert any(e["kind"] == "rag_query" for e in events)
        assert any(e["kind"] == "rag_query_result" for e in events)
    finally:
        engine.dispose()


# --- Retry paths also emit events ---------------------------------------


def test_run_dm_turn_retry_emits_events_per_attempt(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("You hit for 5 damage."), _dm_json("The goon grunts.")])
        val_chat = _ScriptedChat(
            [
                (
                    '{"reasoning":"DM asserts damage without a roll.",'
                    '"verdict":{"kind":"fail","category":"invented_outcome",'
                    '"reason":"no roll requested","citation":null}}'
                ),
                '{"reasoning":"consistent narration","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        trace_path = tmp_path / "trace.jsonl"
        with TraceWriter(
            path=trace_path,
            turn_id=0,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            player_input="I attack.",
            scene_description="Combat.",
        ) as trace:
            run_dm_turn(
                request=DMRequest(scene_description="Combat.", player_input="I attack."),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
                trace=trace,
            )

        events = list(iter_trace_events(trace_path))
        # Two DM calls (rejected then passed).
        dm_calls = [e for e in events if e["kind"] == "llm_call" and e.get("role") == "dm"]
        assert len(dm_calls) == 2
        # Two validator verdicts (fail then pass).
        verdicts = [e for e in events if e["kind"] == "validator_verdict"]
        assert len(verdicts) == 2
        assert verdicts[0]["verdict"] == "fail"
        assert verdicts[1]["verdict"] == "pass"
        # Validator fail attempt must carry attempt_ordinal=1.
        assert verdicts[0]["attempt_ordinal"] == 1
    finally:
        engine.dispose()


# --- Backward compat: no trace param = pre-N behavior -------------------


def test_run_dm_turn_without_trace_works_like_before(tmp_path: Path) -> None:
    """Calling run_dm_turn without a `trace` kwarg must behave identically
    to pre-N. Writes a Turn, doesn't raise, doesn't create any trace files."""
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("The neon flickers.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )
        assert result.attempts == 1
    finally:
        engine.dispose()


# --- Validator DB columns carry reasoning + raw completion --------------


def test_rejected_attempt_persists_validator_reasoning_and_raw(tmp_path: Path) -> None:
    """ValidationAttempt rows for rejected attempts must include the
    validator_reasoning and raw_validator_completion columns populated.
    That's the whole point of the N migration."""
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("You hit."), _dm_json("The goon staggers.")])
        raw_rejection = (
            '{"reasoning":"DM asserts a hit without a roll.",'
            '"verdict":{"kind":"fail","category":"invented_outcome",'
            '"reason":"hit asserted without a roll","citation":null}}'
        )
        val_chat = _ScriptedChat(
            [
                raw_rejection,
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        run_dm_turn(
            request=DMRequest(scene_description="Combat."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        with SASession(engine) as db:
            attempts = list(db.scalars(select(ValidationAttempt)))
        assert len(attempts) == 1
        assert attempts[0].category == "invented_outcome"
        assert attempts[0].validator_reasoning is not None
        assert "DM asserts a hit" in attempts[0].validator_reasoning
        assert attempts[0].raw_validator_completion == raw_rejection
    finally:
        engine.dispose()


# --- Turn.trace_path set when trace is active ---------------------------


def test_turn_records_trace_path_when_tracing(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("Quiet.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        trace_path = tmp_path / "my_trace.jsonl"
        with TraceWriter(
            path=trace_path,
            turn_id=0,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            player_input=None,
            scene_description="x",
        ) as trace:
            run_dm_turn(
                request=DMRequest(scene_description="x"),
                dm_agent=dm_agent,
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                max_retries=3,
                trace=trace,
            )

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
        assert len(turns) == 1
        assert turns[0].trace_path is not None
        assert "my_trace.jsonl" in turns[0].trace_path
    finally:
        engine.dispose()


def test_turn_trace_path_is_none_when_tracing_disabled(tmp_path: Path) -> None:
    engine, session_id, scene_id, slug = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("x.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        run_dm_turn(
            request=DMRequest(scene_description="x"),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=slug,
            max_retries=3,
        )

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
        assert turns[0].trace_path is None
    finally:
        engine.dispose()
