"""Tests for run_dm_turn's delegation fan-out to NPC agents (M7 G13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.npc import NPCAgent, NPCRequest
from chrome_and_neon.agents.validator import ValidatorAgent
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator import NpcTurnResult, run_dm_turn
from chrome_and_neon.orchestrator.run_dm_turn import DMTurnResult
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import NPC, Turn, ValidationAttempt
from chrome_and_neon.state.repo import (
    create_campaign,
    create_npc,
    ensure_open_session_and_scene,
)

SLUG = "neon-dreams"


def _dm_json(narration: str, delegated_lines: list[dict[str, str]] | None = None) -> str:
    return json.dumps({"narration": narration, "delegated_lines": delegated_lines or []})


def _npc_json(dialog: str, self_observation: str | None = None) -> str:
    return json.dumps(
        {
            "dialog": dialog,
            "stage_direction": None,
            "self_observation": self_observation,
        }
    )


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


def _mk_env(tmp_path: Path) -> tuple[Engine, CampaignMemoryStore, StubEmbedder, int, int]:
    create_campaign(tmp_path, name="Neon Dreams")
    engine = open_engine(tmp_path, SLUG)
    session_id, scene_id = ensure_open_session_and_scene(engine)
    store = CampaignMemoryStore.open(tmp_path, SLUG)
    embedder = StubEmbedder(dim=16)
    return engine, store, embedder, session_id, scene_id


def _factory_from_scripts(scripts: dict[str, list[str]]):
    """Build a factory that maps npc_slug -> an NPCAgent backed by its own
    scripted chat. Each slug's script is consumed in call order.
    """
    fakes: dict[str, _ScriptedChat] = {
        slug: _ScriptedChat(lines) for slug, lines in scripts.items()
    }

    def _factory(npc: NPC) -> NPCAgent:
        chat = fakes[npc.slug]
        return NPCAgent(
            chat_fn=chat,
            model="npc-model",
            npc=NPCRequest(
                npc_slug=npc.slug,
                npc_name=npc.name,
                npc_role=npc.role,
                npc_pronouns=npc.pronouns,
                npc_dossier=npc.dossier_text,
                scene_description="(placeholder)",
                dm_narration="(placeholder)",
                delegation_context="(placeholder)",
            ),
        )

    _factory.fakes = fakes  # type: ignore[attr-defined]
    return _factory


# ---------------------------------------------------------------------------
# Backward compatibility: no factory, no delegations
# ---------------------------------------------------------------------------


def test_no_factory_no_delegations_records_only_dm_turn(tmp_path: Path) -> None:
    """Pre-M7 call pattern (no npc_agent_factory) works exactly as before."""
    engine, _store, _embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        dm_chat = _ScriptedChat([_dm_json("The alley is quiet.")])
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
            campaign_slug=SLUG,
            max_retries=3,
        )

        assert isinstance(result, DMTurnResult)
        assert result.npc_turns == []

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
        assert len(turns) == 1
        assert turns[0].speaker_npc_slug is None
    finally:
        engine.dispose()


def test_factory_but_empty_delegations_records_only_dm_turn(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )
        dm_chat = _ScriptedChat([_dm_json("Quiet.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")
        factory = _factory_from_scripts({"maya": []})

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )

        assert result.npc_turns == []
        # DM got the "AVAILABLE NAMED NPCs" block because Maya is seeded.
        assert "AVAILABLE NAMED NPCs" in dm_chat.messages_seen[0][1].content
        assert "maya" in dm_chat.messages_seen[0][1].content
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Happy-path delegation fan-out
# ---------------------------------------------------------------------------


def test_one_delegation_spawns_one_npc_turn_in_ordinal_order(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )

        dm_chat = _ScriptedChat(
            [
                _dm_json(
                    "You step into the rain.",
                    delegated_lines=[{"npc_slug": "maya", "context": "Maya greets warily."}],
                )
            ]
        )
        # Validator: first call validates DM narration, second call validates NPC.
        val_chat = _ScriptedChat(
            [
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")
        factory = _factory_from_scripts({"maya": [_npc_json('"Took you long enough."')]})

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )

        assert len(result.npc_turns) == 1
        npc_result: NpcTurnResult = result.npc_turns[0]
        assert npc_result.speaker_npc_slug == "maya"
        assert npc_result.dialog == '"Took you long enough."'

        # Two Turn rows: 1 DM (speaker=None), 2 NPC (speaker=maya). Ordinals 1, 2.
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn).order_by(Turn.ordinal)))
        assert len(turns) == 2
        assert turns[0].speaker_npc_slug is None
        assert turns[0].ordinal == 1
        assert turns[1].speaker_npc_slug == "maya"
        assert turns[1].ordinal == 2
    finally:
        engine.dispose()


def test_two_delegations_spawn_two_npc_turns(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )
        create_npc(
            engine,
            slug="rex",
            name="Rex",
            role="solo",
            pronouns="he/him",
            dossier_text="x",
        )

        dm_chat = _ScriptedChat(
            [
                _dm_json(
                    "The scene sets.",
                    delegated_lines=[
                        {"npc_slug": "maya", "context": "Maya greets."},
                        {"npc_slug": "rex", "context": "Rex grunts."},
                    ],
                )
            ]
        )
        val_chat = _ScriptedChat(
            [
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',  # DM
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',  # Maya
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',  # Rex
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")
        factory = _factory_from_scripts(
            {
                "maya": [_npc_json('"Hello."')],
                "rex": [_npc_json('"Mm."')],
            }
        )

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )
        assert len(result.npc_turns) == 2
        assert [r.speaker_npc_slug for r in result.npc_turns] == ["maya", "rex"]

        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn).order_by(Turn.ordinal)))
        assert [t.speaker_npc_slug for t in turns] == [None, "maya", "rex"]
    finally:
        engine.dispose()


def test_second_npc_in_turn_sees_first_npcs_dialog(tmp_path: Path) -> None:
    """When the DM delegates two NPC lines in one turn, the second NPC's
    request must include the first NPC's dialog in `prior_npc_lines` so
    the second NPC can react naturally (M7 'no NPC->NPC dialog' non-goal
    lift). Rendered into the second NPC's user message under the
    'PRIOR NPC LINES THIS TURN' header."""
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )
        create_npc(
            engine,
            slug="rex",
            name="Rex",
            role="solo",
            pronouns="he/him",
            dossier_text="x",
        )

        dm_chat = _ScriptedChat(
            [
                _dm_json(
                    "The alley is tense.",
                    delegated_lines=[
                        {"npc_slug": "maya", "context": "Maya calls to Rex."},
                        {"npc_slug": "rex", "context": "Rex answers Maya."},
                    ],
                )
            ]
        )
        val_chat = _ScriptedChat(
            [
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',  # DM
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',  # Maya
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',  # Rex
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")
        factory = _factory_from_scripts(
            {
                "maya": [_npc_json('"Rex, the backup ready?"')],
                "rex": [_npc_json('"Always."')],
            }
        )

        run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )

        # The second NPC (rex) must have seen maya's line in its user message.
        rex_fake = factory.fakes["rex"]  # type: ignore[attr-defined]
        assert len(rex_fake.messages_seen) >= 1, "rex's agent was invoked"
        rex_user_msg = rex_fake.messages_seen[0][1].content
        assert "PRIOR NPC LINES THIS TURN" in rex_user_msg
        assert "Rex, the backup ready?" in rex_user_msg
        assert "Maya" in rex_user_msg

        # Maya, being first, must NOT see a prior-lines block.
        maya_fake = factory.fakes["maya"]  # type: ignore[attr-defined]
        maya_user_msg = maya_fake.messages_seen[0][1].content
        assert "PRIOR NPC LINES THIS TURN" not in maya_user_msg
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Unseeded slug -> MALFORMED retry
# ---------------------------------------------------------------------------


def test_unseeded_slug_triggers_dm_retry(tmp_path: Path) -> None:
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        # Do NOT seed "ghost". The DM references it -> MALFORMED, retry, clean.
        dm_chat = _ScriptedChat(
            [
                _dm_json(
                    "Opening.",
                    delegated_lines=[{"npc_slug": "ghost", "context": "Ghost speaks."}],
                ),
                _dm_json("Scene settles."),  # retry with no delegation
            ]
        )
        val_chat = _ScriptedChat(
            ['{"reasoning":"ok","verdict":{"kind":"pass"}}']
        )  # second DM passes
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")
        factory = _factory_from_scripts({})

        result = run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )
        assert result.attempts == 2
        assert result.narration == "Scene settles."
        assert result.npc_turns == []

        with SASession(engine) as db:
            attempts = list(db.scalars(select(ValidationAttempt)))
            turns = list(db.scalars(select(Turn)))
        assert len(attempts) == 1
        assert attempts[0].category == "malformed"
        assert len(turns) == 1
    finally:
        engine.dispose()


def test_validator_receives_seeded_npc_list_for_inline_voice_check(tmp_path: Path) -> None:
    """M7.5 N+: the DM-mode validator request must carry the active
    seeded-NPC list so the validator can flag DM inline-voicing as
    meta_break. Retired NPCs must be excluded (they can't be
    inline-voiced -- they're not in play)."""
    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya Luxembourg",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )
        # Rex is seeded then retired -- should NOT appear in seeded_npcs.
        create_npc(
            engine,
            slug="rex",
            name="Rex Chen",
            role="solo",
            pronouns="he/him",
            dossier_text="y",
        )
        from chrome_and_neon.state.repo import retire_npc as _retire

        _retire(engine, "rex")

        dm_chat = _ScriptedChat([_dm_json("The alley is quiet.")])
        val_chat = _ScriptedChat(['{"reasoning":"ok","verdict":{"kind":"pass"}}'])
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        # Capture the ValidatorRequest via build_messages spy.
        from chrome_and_neon.agents.validator import ValidatorRequest

        captured: list[ValidatorRequest] = []
        original_build = validator.build_messages

        def spy(req: ValidatorRequest) -> Any:
            captured.append(req)
            return original_build(req)

        validator.build_messages = spy  # type: ignore[method-assign]

        factory = _factory_from_scripts({"maya": []})
        run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )

        assert len(captured) == 1
        seeded = captured[0].seeded_npcs
        # Only Maya -- Rex is retired and must be excluded.
        assert seeded == [("maya", "Maya Luxembourg")]
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Summarizer ordering: runs AFTER last NPC turn
# ---------------------------------------------------------------------------


def test_dossier_facts_always_flow_into_validator_canon_for_seeded_npcs(
    tmp_path: Path,
) -> None:
    """M7.5 G: when the DM turn has seeded NPCs, their dossier facts (written
    to semantic memory at seed time) MUST appear in the validator's
    canon_context regardless of whether the scene-description seed-text
    triggers vector retrieval. This is the always-on canon path that closes
    the dossier-drift gap.
    """
    from datetime import UTC, datetime

    from chrome_and_neon.agents.validator import ValidatorRequest
    from chrome_and_neon.memory import semantic as mem_semantic
    from chrome_and_neon.rag.embedder import StubEmbedder

    engine, store, _embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        # Seed an NPC and write one dossier fact to semantic canon
        # (simulating what seed-npc would do at M7.5 D).
        create_npc(
            engine,
            slug="maya",
            name="Maya Luxembourg",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )
        real_embedder = StubEmbedder(dim=16)
        mem_semantic.write_fact(
            engine=engine,
            store=store,
            embedder=real_embedder,
            campaign_slug=SLUG,
            source_scene_id=None,
            source_turn_id=None,
            subject="Maya Luxembourg",
            fact_category="npc",
            fact_text="Maya Luxembourg has a Militech cyberarm on her left side.",
            created_at=datetime.now(UTC),
        )

        # DM narrates a scene whose text has nothing to do with cyberware
        # (so vector-similarity retrieval wouldn't surface the fact).
        dm_chat = _ScriptedChat(
            [
                _dm_json(
                    "You walk along a river of synthetic neon.",
                    delegated_lines=[{"npc_slug": "maya", "context": "Maya greets."}],
                )
            ]
        )
        val_chat = _ScriptedChat(
            [
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")

        # Spy on the validator's canon_context. Post-L2 (M7.5 N) the
        # orchestrator calls chat_fn directly, not invoke(); build_messages
        # is the single path every ValidatorRequest passes through.
        captured: list[ValidatorRequest] = []
        original_build_messages = validator.build_messages

        def spy(req: ValidatorRequest) -> object:
            captured.append(req)
            return original_build_messages(req)

        validator.build_messages = spy  # type: ignore[method-assign]

        factory = _factory_from_scripts({"maya": [_npc_json('"Hi."')]})
        run_dm_turn(
            request=DMRequest(scene_description="A river of neon."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            memory_store=store,
            embedder=real_embedder,
            npc_agent_factory=factory,
        )

        # The DM turn's validator call is the first capture. Its canon_context
        # must include the cyberarm fact even though the scene text never
        # mentions cyberware.
        assert len(captured) >= 1
        dm_canon_texts = {c.text for c in captured[0].canon_context}
        assert any("Militech cyberarm" in t for t in dm_canon_texts), (
            f"Expected Maya's cyberarm fact in DM validator canon_context; got: {dm_canon_texts!r}"
        )
    finally:
        engine.dispose()


def test_summarizer_only_runs_after_last_npc_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    engine, store, embedder, session_id, scene_id = _mk_env(tmp_path)
    try:
        create_npc(
            engine,
            slug="maya",
            name="Maya",
            role="fixer",
            pronouns="she/her",
            dossier_text="x",
        )

        dm_chat = _ScriptedChat(
            [
                _dm_json(
                    "Quiet.",
                    delegated_lines=[{"npc_slug": "maya", "context": "Maya greets."}],
                )
            ]
        )
        val_chat = _ScriptedChat(
            [
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
                '{"reasoning":"ok","verdict":{"kind":"pass"}}',
            ]
        )
        dm_agent = DMAgent(chat_fn=dm_chat, model="dm-model")
        validator = ValidatorAgent(chat_fn=val_chat, model="val-model")
        factory = _factory_from_scripts({"maya": [_npc_json('"Hi."')]})

        summarizer_calls: list[int] = []

        def spy_summarize(**kwargs: Any) -> None:
            # Record how many turns exist when summarizer is called.
            with SASession(engine) as db:
                n = len(list(db.scalars(select(Turn))))
            summarizer_calls.append(n)

        mod = sys.modules["chrome_and_neon.orchestrator.run_dm_turn"]
        monkeypatch.setattr(mod, "maybe_summarize_scene", spy_summarize)

        sentinel_summarizer = object()

        run_dm_turn(
            request=DMRequest(scene_description="Scene."),
            dm_agent=dm_agent,
            validator_agent=validator,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=SLUG,
            max_retries=3,
            summarizer_agent=sentinel_summarizer,  # type: ignore[arg-type]
            memory_store=store,
            embedder=embedder,
            npc_agent_factory=factory,
        )

        # Summarizer fires ONCE, and at that point BOTH turns exist.
        assert summarizer_calls == [2]
    finally:
        engine.dispose()
