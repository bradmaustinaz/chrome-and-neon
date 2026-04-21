"""Tests for chrome_and_neon.orchestrator.run_npc_turn (M7 G11)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.npc import NPCAgent, NPCRequest
from chrome_and_neon.agents.validator import ValidatorAgent
from chrome_and_neon.memory import character as memory_character
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator.run_npc_turn import (
    NpcTurnResult,
    run_npc_turn,
)
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord, Turn, ValidationAttempt
from chrome_and_neon.state.repo import (
    create_campaign,
    create_npc,
    ensure_open_session_and_scene,
)

SLUG = "neon-dreams"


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


def _stub_rag(text: str, *, chunk_types: list[str], top_k: int) -> list[Citation]:
    return []


def _maya_req() -> NPCRequest:
    return NPCRequest(
        npc_slug="maya",
        npc_name="Maya Luxembourg",
        npc_role="fixer",
        npc_pronouns="she/her",
        npc_dossier="Runs a shop out of The Afterlife.",
        scene_description="(placeholder)",
        dm_narration="(placeholder)",
        delegation_context="(placeholder)",
    )


def _npc_json(
    dialog: str,
    stage_direction: str | None = None,
    self_observation: str | None = None,
) -> str:
    return json.dumps(
        {
            "dialog": dialog,
            "stage_direction": stage_direction,
            "self_observation": self_observation,
        }
    )


def _mk_env(tmp_path: Path) -> tuple[Engine, CampaignMemoryStore, StubEmbedder, int, int]:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, SLUG)
    session_id, scene_id = ensure_open_session_and_scene(engine)
    store = CampaignMemoryStore.open(tmp_path, SLUG)
    embedder = StubEmbedder(dim=16)
    create_npc(
        engine,
        slug="maya",
        name="Maya Luxembourg",
        role="fixer",
        pronouns="she/her",
        dossier_text="Runs a shop out of The Afterlife.",
    )
    return engine, store, embedder, session_id, scene_id


def _npc_agent(script: list[str]) -> tuple[NPCAgent, _ScriptedChat]:
    chat = _ScriptedChat(script)
    agent = NPCAgent(chat_fn=chat, model="npc-model", npc=_maya_req())
    return agent, chat


def _validator(script: list[str]) -> tuple[ValidatorAgent, _ScriptedChat]:
    chat = _ScriptedChat(script)
    agent = ValidatorAgent(chat_fn=chat, model="val-model")
    return agent, chat


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_happy_path_records_turn_with_speaker_and_returns_result(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        npc_agent, _npc_chat = _npc_agent(
            [_npc_json('"Took you long enough."', stage_direction="leans back")]
        )
        validator, _val_chat = _validator(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])

        result = run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="You step out of the rain, hands visible.",
            player_input="You got my chip?",
            delegation_context="Maya greets the PC warily.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="A rainy alley.",
            max_retries=3,
            canon_ctx=[],
        )

        assert isinstance(result, NpcTurnResult)
        assert result.dialog == '"Took you long enough."'
        assert result.stage_direction == "leans back"
        assert result.attempts == 1

        # Turn row written with speaker_npc_slug and narration = dialog.
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
        assert len(turns) == 1
        assert turns[0].speaker_npc_slug == "maya"
        assert turns[0].narration == '"Took you long enough."'
        assert result.turn_id == turns[0].id
    finally:
        engine.dispose()


def test_happy_path_writes_self_observation_when_present(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        npc_agent, _ = _npc_agent(
            [_npc_json('"Yeah."', self_observation="The PC came alone this time.")]
        )
        validator, _ = _validator(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])

        run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="She eyes you.",
            player_input="alone today",
            delegation_context="Maya notes PC came alone.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="An alley.",
            max_retries=3,
            canon_ctx=[],
        )

        # One character MemoryRecord written with npc_id=maya, kind=about_pc.
        with SASession(engine) as db:
            records = list(db.scalars(select(MemoryRecord).where(MemoryRecord.npc_id == "maya")))
        assert len(records) == 1
        assert records[0].observation_kind == "about_pc"
        assert records[0].text == "The PC came alone this time."
        assert records[0].scene_id == scene_id
    finally:
        engine.dispose()


def test_no_self_observation_no_extra_memory_record(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        npc_agent, _ = _npc_agent([_npc_json('"Hi."')])
        validator, _ = _validator(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])

        run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="She nods.",
            player_input=None,
            delegation_context="Maya greets tersely.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="An alley.",
            max_retries=3,
            canon_ctx=[],
        )

        with SASession(engine) as db:
            records = list(db.scalars(select(MemoryRecord)))
        assert records == []
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Retry + validator rejection paths
# ---------------------------------------------------------------------------


def test_validator_rejection_retries_then_passes(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        npc_agent, _ = _npc_agent(
            [_npc_json('"You hit me for 5 damage."'), _npc_json('"Watch yourself."')]
        )
        validator, _ = _validator(
            [
                (
                    '{"reasoning":"NPC line asserts a damage number; mechanical resolution '
                    'belongs to the rules engine.",'
                    '"verdict":{"kind":"fail","category":"invented_outcome",'
                    '"reason":"NPC asserted damage without a roll.","citation":null}}'
                ),
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )

        result = run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="Maya eyes you.",
            player_input="attack",
            delegation_context="Maya responds to threat.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="Tense alley.",
            max_retries=3,
            canon_ctx=[],
        )
        assert result.attempts == 2
        assert result.dialog == '"Watch yourself."'

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(db.scalars(select(ValidationAttempt)))
        assert len(turns) == 1
        assert len(attempts) == 1
        assert attempts[0].category == "invented_outcome"
        assert attempts[0].turn_id == turns[0].id
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# NPC own-memory integration
# ---------------------------------------------------------------------------


def test_npc_own_memory_flows_into_request(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        # Seed one prior observation Maya has about the PC.
        memory_character.write_observation(
            engine=engine,
            store=store,
            embedder=embedder,
            campaign_slug=SLUG,
            npc_id="maya",
            scene_id=scene_id,
            observation_kind="about_pc",
            observation_text="The PC paid in eddies last time -- reliable.",
            created_at=datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC),
        )

        npc_agent, npc_chat = _npc_agent([_npc_json('"Reliable as ever."')])
        validator, _ = _validator(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])

        run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="The PC arrives.",
            player_input="got the payment",
            delegation_context="Maya acknowledges payment.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="An alley.",
            max_retries=3,
            canon_ctx=[],
        )

        # The NPC saw its own prior memory in the first (and only) call.
        assert len(npc_chat.messages_seen) == 1
        user_content = npc_chat.messages_seen[0][1].content
        assert "paid in eddies" in user_content
    finally:
        engine.dispose()


def test_validator_receives_npc_memory_as_canon(tmp_path: Path) -> None:
    """In NPC mode the validator's canon_context = semantic canon + NPC memory."""
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        memory_character.write_observation(
            engine=engine,
            store=store,
            embedder=embedder,
            campaign_slug=SLUG,
            npc_id="maya",
            scene_id=scene_id,
            observation_kind="about_self",
            observation_text="My left arm is cyberware from the 4th Corp War.",
            created_at=datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC),
        )

        npc_agent, _ = _npc_agent([_npc_json('"Yeah."')])
        validator, val_chat = _validator(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])

        canon_fact = MemoryCitation(
            text="The Afterlife is a neutral fixer hub.",
            memory_type="semantic",
            chroma_id="sem-afterlife",
            scene_id=None,
            turn_id_first=None,
            turn_id_last=None,
            subject="The Afterlife",
            created_at_iso="2026-01-01T00:00:00+00:00",
            score=0.9,
        )

        run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="Maya leans back.",
            player_input="ask about arm",
            delegation_context="Maya mentions history.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="An alley.",
            max_retries=3,
            canon_ctx=[canon_fact],
        )

        assert len(val_chat.messages_seen) == 1
        user_content = val_chat.messages_seen[0][1].content
        assert "SPEAKER MODE: npc (maya)" in user_content
        assert "Afterlife is a neutral fixer hub" in user_content
        assert "My left arm is cyberware" in user_content
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Validator exhaustion
# ---------------------------------------------------------------------------


def test_npc_canon_contradiction_rejection_then_pass(tmp_path: Path) -> None:
    """Live-reject flow for NPC dialog that contradicts canon (M7.5 N+).

    Closes the "Canon-contradiction rejection for NPC dialog not
    live-verified" non-goal. Previously the NPC-mode validator path
    had been exercised only with invented_outcome and meta_break; this
    test drives the canon_contradiction category end-to-end so we
    know the NPC retry loop handles dossier/self-memory drift the
    same way it handles mechanical or meta drift.
    """
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        # First attempt: Maya says something that contradicts her dossier
        # (canonically she lost her LEFT arm; here she claims she still has
        # it). Validator should reject with canon_contradiction. Retry:
        # Maya corrects herself and the second line passes.
        npc_agent, _ = _npc_agent(
            [
                _npc_json('"I raised my left hand to the keypad."'),
                _npc_json('"I stepped forward, chrome arm catching the light."'),
            ]
        )
        validator, _ = _validator(
            [
                (
                    '{"reasoning":"NPC dialog asserts she used her left hand, but dossier '
                    'canon states Maya lost her left arm in the 4th Corp War. This is a '
                    'direct contradiction of her own dossier.",'
                    '"verdict":{"kind":"fail","category":"canon_contradiction",'
                    '"reason":"Maya\'s dossier says she lost her left arm -- she cannot '
                    'have raised her left hand.","citation":null}}'
                ),
                '{"reasoning":"NPC line is consistent with her chrome left arm.",'
                '"verdict":{"kind":"pass"}}',
            ]
        )

        result = run_npc_turn(
            npc=npc,
            npc_agent=npc_agent,
            dm_narration="Maya approaches the keypad.",
            player_input=None,
            delegation_context="Maya opens the door.",
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            memory_store=store,
            embedder=embedder,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            scene_description="Maya's back office.",
            max_retries=3,
            canon_ctx=[],
        )

        # End-to-end: rejection recorded with canon_contradiction category,
        # retry succeeded, final Turn persisted.
        assert result.attempts == 2
        assert "chrome arm" in result.dialog

        with SASession(engine) as db:
            attempts = list(db.scalars(select(ValidationAttempt)))
            turns = list(db.scalars(select(Turn)))
        assert len(attempts) == 1
        assert attempts[0].category == "canon_contradiction"
        assert "lost her left arm" in (attempts[0].reason or "")
        assert attempts[0].validator_reasoning is not None
        assert "direct contradiction" in attempts[0].validator_reasoning
        assert len(turns) == 1
        assert turns[0].speaker_npc_slug == "maya"
    finally:
        engine.dispose()


def test_validator_exhaustion_bubbles_up(tmp_path: Path) -> None:
    from chrome_and_neon.orchestrator.run_dm_turn import ValidatorExhaustedError

    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        from chrome_and_neon.state.repo import get_npc_by_slug

        npc = get_npc_by_slug(engine, "maya")
        assert npc is not None

        npc_agent, _ = _npc_agent(
            [
                _npc_json('"a"'),
                _npc_json('"b"'),
                _npc_json('"c"'),
                _npc_json('"d"'),
            ]
        )
        validator, _ = _validator(
            [
                (
                    f'{{"reasoning":"meta break r{i}",'
                    '"verdict":{"kind":"fail","category":"meta_break",'
                    f'"reason":"r{i}","citation":null}}' + "}"
                )
                for i in range(4)
            ]
        )

        with pytest.raises(ValidatorExhaustedError):
            run_npc_turn(
                npc=npc,
                npc_agent=npc_agent,
                dm_narration="x",
                player_input=None,
                delegation_context="x",
                validator_agent=validator,
                rag_query=_stub_rag,
                engine=engine,
                memory_store=store,
                embedder=embedder,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=SLUG,
                scene_description="x",
                max_retries=3,
                canon_ctx=[],
            )

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            attempts = list(db.scalars(select(ValidationAttempt)))
        assert turns == []
        assert len(attempts) == 4
        for a in attempts:
            assert a.turn_id is None
    finally:
        engine.dispose()
