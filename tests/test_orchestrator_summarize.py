"""Tests for chrome_and_neon.orchestrator.summarize_scene.

Covers:
- Below-threshold short-circuit (no state touched).
- Firing above threshold writes one episodic + N semantic + M npc rows.
- Existing semantic facts are fed to the summarizer as candidates.
- SummarizerProtocolError propagates; turns stay unsummarized.
- Empty scene returns None even when threshold=0.
- supersedes_ids are dropped in M6 (documents the known limitation).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.agents.summarizer import (
    SummarizerAgent,
    SummarizerProtocolError,
    SummarizerRequest,
)
from chrome_and_neon.memory import semantic as memory_semantic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.openrouter import ChatMessage, ChatResponse
from chrome_and_neon.orchestrator.summarize_scene import maybe_summarize_scene
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord, Turn
from chrome_and_neon.state.repo import (
    create_campaign,
    ensure_open_session_and_scene,
    record_turn,
)

SLUG = "neon-dreams"
NAME = "Neon Dreams"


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
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        self.messages_seen.append(list(messages))
        content = self.contents.pop(0)
        return ChatResponse(content=content, model=model)


def _happy_summary_json(
    episodic: str = "The scene happened.",
    *,
    semantic_facts: list[dict[str, Any]] | None = None,
    npc_observations: list[dict[str, Any]] | None = None,
) -> str:
    import json

    payload = {
        "episodic_summary": episodic,
        "semantic_facts": semantic_facts or [],
        "npc_observations": npc_observations or [],
    }
    return json.dumps(payload)


def _mk_campaign(
    tmp_path: Path,
) -> tuple[Any, CampaignMemoryStore, StubEmbedder, int, int]:
    """Create campaign, open engine + store, ensure session/scene.

    Returns (engine, store, embedder, session_id, scene_id).
    """
    create_campaign(tmp_path, name=NAME)
    engine = open_engine(tmp_path, SLUG)
    store = CampaignMemoryStore.open(tmp_path, SLUG)
    embedder = StubEmbedder(dim=16)
    session_id, scene_id = ensure_open_session_and_scene(engine)
    return engine, store, embedder, session_id, scene_id


def _seed_turn(
    engine: Any,
    *,
    scene_id: int,
    player_input: str | None,
    narration: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    speaker_npc_slug: str | None = None,
) -> Turn:
    return record_turn(
        engine,
        scene_id=scene_id,
        player_input=player_input,
        narration=narration,
        model="dm-model",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        speaker_npc_slug=speaker_npc_slug,
    )


class TestBelowThreshold:
    def test_no_summarize_below_threshold(self, tmp_path: Path) -> None:
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Look around.",
                narration="Rain falls.",
                prompt_tokens=250,
                completion_tokens=250,
            )
            chat = _ScriptedChat([])  # Must never be called.
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            result = maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="A quiet alley.",
                threshold=4000,
            )

            assert result is None
            # No chat calls, no memory records, turn stays unsummarized.
            assert chat.messages_seen == []
            with SASession(engine) as db:
                records = list(db.scalars(select(MemoryRecord)))
                turns = list(db.scalars(select(Turn)))
            assert records == []
            assert len(turns) == 1
            assert turns[0].summarized_at is None
            assert store.count_episodic() == 0
            assert store.count_semantic() == 0
            assert store.count_npc() == 0
        finally:
            engine.dispose()


class TestFiresAtThreshold:
    def test_summarize_fires_at_threshold(self, tmp_path: Path) -> None:
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            # Three turns summing to 4500 tokens (above 4000 threshold).
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Scan the lobby.",
                narration="You see two guards.",
                prompt_tokens=750,
                completion_tokens=750,
            )
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Take the side corridor.",
                narration="The corridor is dim.",
                prompt_tokens=750,
                completion_tokens=750,
            )
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Jack into the terminal.",
                narration="You slot the plug in.",
                prompt_tokens=750,
                completion_tokens=750,
            )

            chat = _ScriptedChat(
                [
                    _happy_summary_json(
                        episodic=(
                            "V infiltrated the Arasaka lobby, slipped past guards, and jacked in."
                        ),
                        semantic_facts=[
                            {
                                "fact_text": "Arasaka lobby has two guards on duty.",
                                "subject": "Arasaka lobby",
                                "fact_category": "location",
                                "supersedes_ids": [],
                            },
                            {
                                "fact_text": "V prefers the side corridor for infiltration.",
                                "subject": "V",
                                "fact_category": "npc",
                                "supersedes_ids": [],
                            },
                        ],
                        npc_observations=[
                            {
                                "npc_id": "guard-a",
                                "observation_text": "Heard footsteps in the corridor.",
                                "observation_kind": "about_world",
                            },
                        ],
                    )
                ]
            )
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            report = maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="Arasaka corporate lobby, night.",
                threshold=4000,
            )

            assert report is not None
            assert report.episodic_written == 1
            assert report.semantic_written == 2
            assert report.npc_written == 1
            assert report.superseded == 0

            # All three turns should now be marked summarized.
            with SASession(engine) as db:
                turns = list(db.scalars(select(Turn).order_by(Turn.ordinal)))  # type: ignore[arg-type]
                records = list(db.scalars(select(MemoryRecord)))
            assert len(turns) == 3
            for t in turns:
                assert t.summarized_at is not None

            # Memory record count: 1 episodic + 2 semantic + 1 npc = 4.
            assert len(records) == 4
            assert store.count_episodic() == 1
            assert store.count_semantic() == 2
            assert store.count_npc() == 1
        finally:
            engine.dispose()


class TestCandidateSeeding:
    def test_summarize_seeds_existing_fact_candidates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            # Prime: write a semantic fact that the scene description will
            # (approximately) retrieve.
            memory_semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=scene_id,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
                created_at=datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC),
            )

            # Enough turns to cross threshold.
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Enter the clinic.",
                narration="Maya nods at you.",
                prompt_tokens=2500,
                completion_tokens=2500,
            )

            # Capture the request the summarizer saw.
            captured_request: dict[str, SummarizerRequest] = {}

            chat = _ScriptedChat([_happy_summary_json()])
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            # Post-L3 (M7.5 N) the orchestrator calls invoke_with_messages to
            # capture the full prompt for tracing. build_messages is the
            # single path the SummarizerRequest passes through in both modes.
            real_build_messages = agent.build_messages

            def spy_build_messages(req: SummarizerRequest) -> Any:
                captured_request["req"] = req
                return real_build_messages(req)

            monkeypatch.setattr(agent, "build_messages", spy_build_messages)

            maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="Maya Chen's ripperdoc clinic on Heywood.",
                threshold=4000,
            )

            assert "req" in captured_request
            req = captured_request["req"]
            # At least one candidate was retrieved (we just wrote one, and
            # the scene description mentions Maya).
            assert len(req.existing_fact_candidates) >= 1
            subjects = {c.subject for c in req.existing_fact_candidates}
            assert "Maya Chen" in subjects
        finally:
            engine.dispose()


class TestProtocolErrorPropagates:
    def test_summarizer_protocol_error_propagates(self, tmp_path: Path) -> None:
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Something.",
                narration="Something happened.",
                prompt_tokens=2500,
                completion_tokens=2500,
            )
            # Garbage JSON -> SummarizerProtocolError inside parse_response.
            chat = _ScriptedChat(["not json at all"])
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            with pytest.raises(SummarizerProtocolError):
                maybe_summarize_scene(
                    engine=engine,
                    memory_store=store,
                    embedder=embedder,
                    summarizer_agent=agent,
                    campaign_slug=SLUG,
                    session_id=session_id,
                    scene_id=scene_id,
                    scene_description="A scene.",
                    threshold=4000,
                )

            # Fail-safe: turns NOT marked summarized, no memory written.
            with SASession(engine) as db:
                turns = list(db.scalars(select(Turn)))
                records = list(db.scalars(select(MemoryRecord)))
            assert len(turns) == 1
            assert turns[0].summarized_at is None
            assert records == []
            assert store.count_episodic() == 0
        finally:
            engine.dispose()


class TestEmptySceneAboveThreshold:
    def test_empty_scene_returns_none_even_above_threshold(self, tmp_path: Path) -> None:
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            # No turns, threshold=0 -> still returns None (nothing to summarize).
            chat = _ScriptedChat([])  # Must never be called.
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            result = maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="Empty scene.",
                threshold=0,
            )

            assert result is None
            assert chat.messages_seen == []
            with SASession(engine) as db:
                records = list(db.scalars(select(MemoryRecord)))
            assert records == []
        finally:
            engine.dispose()


class TestSupersedesTranslation:
    """End-to-end supersession: LLM quotes real chroma_ids, writer flags the prior row."""

    def test_supersedes_ids_translate_to_real_chroma_ids(self, tmp_path: Path) -> None:
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            # Prime: an existing semantic fact the summarizer might supersede.
            prior_id = memory_semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=scene_id,
                source_turn_id=None,
                subject="Maya",
                fact_category="npc",
                fact_text="Maya works out of Heywood.",
                created_at=datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC),
            )

            # Cross threshold.
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Visit Maya.",
                narration="She's moved.",
                prompt_tokens=2500,
                completion_tokens=2500,
            )

            # Summarizer emits a fact with supersedes_ids = [<real prior_id>].
            # The prompt renders `[id=<prior_id>]`, so a well-behaved LLM
            # quotes it back verbatim.
            chat = _ScriptedChat(
                [
                    _happy_summary_json(
                        episodic="Maya moved her clinic.",
                        semantic_facts=[
                            {
                                "fact_text": "Maya now works out of Watson.",
                                "subject": "Maya",
                                "fact_category": "npc",
                                "supersedes_ids": [prior_id],
                            }
                        ],
                    )
                ]
            )
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            report = maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="Ripperdoc clinic relocation.",
                threshold=4000,
            )

            assert report is not None
            assert report.semantic_written == 1
            # The supersession was applied end-to-end.
            assert report.superseded == 1

            # The prior fact's SQLite row now points at the new one.
            with SASession(engine) as db:
                prior_row = db.scalars(
                    select(MemoryRecord).where(MemoryRecord.chroma_id == prior_id)
                ).one()
            assert prior_row.superseded_by_id is not None
            assert prior_row.superseded_by_id != prior_id
        finally:
            engine.dispose()

    def test_hallucinated_supersedes_ids_are_silently_dropped(self, tmp_path: Path) -> None:
        """Ids the LLM invents (not present in the candidate set) are dropped."""
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            # Prime a real prior fact. The hallucinated id below is NOT this one.
            prior_id = memory_semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=scene_id,
                source_turn_id=None,
                subject="Maya",
                fact_category="npc",
                fact_text="Maya works out of Heywood.",
                created_at=datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC),
            )

            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Visit Maya.",
                narration="She's moved.",
                prompt_tokens=2500,
                completion_tokens=2500,
            )

            chat = _ScriptedChat(
                [
                    _happy_summary_json(
                        episodic="Maya moved her clinic.",
                        semantic_facts=[
                            {
                                "fact_text": "Maya now works out of Watson.",
                                "subject": "Maya",
                                "fact_category": "npc",
                                "supersedes_ids": ["hallucinated-id-not-in-prompt"],
                            }
                        ],
                    )
                ]
            )
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            report = maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="Ripperdoc clinic relocation.",
                threshold=4000,
            )

            assert report is not None
            assert report.semantic_written == 1
            # Hallucinated id was dropped; nothing was superseded.
            assert report.superseded == 0

            # The real prior row is unchanged.
            with SASession(engine) as db:
                prior_row = db.scalars(
                    select(MemoryRecord).where(MemoryRecord.chroma_id == prior_id)
                ).one()
            assert prior_row.superseded_by_id is None
        finally:
            engine.dispose()

    def test_summarizer_receives_seeded_npc_slugs(self, tmp_path: Path) -> None:
        """maybe_summarize_scene must pass the campaign's seeded NPC list
        into SummarizerRequest so the summarizer doesn't hallucinate slugs."""
        from chrome_and_neon.state.repo import create_npc

        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            create_npc(
                engine,
                slug="maya",
                name="Maya Luxembourg",
                role="fixer",
                pronouns="she/her",
                dossier_text="x",
            )
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input=None,
                narration="The alley is quiet.",
                prompt_tokens=2500,
                completion_tokens=2500,
            )

            chat = _ScriptedChat([_happy_summary_json(episodic="x", semantic_facts=[])])
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="A rainy alley.",
                threshold=4000,
            )

            user_msg = chat.messages_seen[0][1].content
            assert "SEEDED NPCs" in user_msg
            assert "maya" in user_msg
            assert "Maya Luxembourg" in user_msg
        finally:
            engine.dispose()

    def test_unseeded_npc_observations_are_dropped(self, tmp_path: Path) -> None:
        """Hallucinated npc_ids from the summarizer must be dropped, same
        pattern as hallucinated supersedes_ids."""
        from chrome_and_neon.state.models import MemoryRecord
        from chrome_and_neon.state.repo import create_npc

        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            create_npc(
                engine,
                slug="maya",
                name="Maya",
                role="fixer",
                pronouns="she/her",
                dossier_text="x",
            )
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input=None,
                narration="x",
                prompt_tokens=2500,
                completion_tokens=2500,
            )

            # Summarizer emits one observation for seeded slug (maya) and one
            # for a hallucinated slug (maya-luxembourg). The second must be
            # dropped before it reaches the writer.
            chat = _ScriptedChat(
                [
                    _happy_summary_json(
                        episodic="Met Maya.",
                        semantic_facts=[],
                        npc_observations=[
                            {
                                "npc_id": "maya",
                                "observation_text": "PC was direct.",
                                "observation_kind": "about_pc",
                            },
                            {
                                "npc_id": "maya-luxembourg",
                                "observation_text": "PC was nervous.",
                                "observation_kind": "about_pc",
                            },
                        ],
                    )
                ]
            )
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="x",
                threshold=4000,
            )

            with SASession(engine) as db:
                npc_recs = list(
                    db.scalars(select(MemoryRecord).where(MemoryRecord.memory_type == "npc"))
                )
            # Only the seeded-slug observation should survive.
            assert len(npc_recs) == 1
            assert npc_recs[0].npc_id == "maya"
        finally:
            engine.dispose()

    def test_summarizer_sees_npc_speaker_attribution(self, tmp_path: Path) -> None:
        """F10: Turn.speaker_npc_slug flows into TurnRecord.speaker_npc_slug so
        the summarizer prompt labels NPC-voiced turns."""
        engine, store, embedder, session_id, scene_id = _mk_campaign(tmp_path)
        try:
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input=None,
                narration="The alley is quiet.",
                prompt_tokens=2000,
                completion_tokens=2000,
            )
            _seed_turn(
                engine,
                scene_id=scene_id,
                player_input="Maya, you got my chip?",
                narration='"Took you long enough, choom."',
                prompt_tokens=500,
                completion_tokens=500,
                speaker_npc_slug="maya",
            )

            chat = _ScriptedChat(
                [
                    _happy_summary_json(
                        episodic="The PC met Maya in the alley.",
                        semantic_facts=[],
                        npc_observations=[],
                    )
                ]
            )
            agent = SummarizerAgent(chat_fn=chat, model="sum-model")

            maybe_summarize_scene(
                engine=engine,
                memory_store=store,
                embedder=embedder,
                summarizer_agent=agent,
                campaign_slug=SLUG,
                session_id=session_id,
                scene_id=scene_id,
                scene_description="A rainy alley.",
                threshold=4000,
            )

            # The summarizer got the prompt with NPC attribution on turn 2.
            assert len(chat.messages_seen) == 1
            user_msg = chat.messages_seen[0][1].content
            assert "Turn 1:" in user_msg
            assert "Turn 2 (NPC maya):" in user_msg
        finally:
            engine.dispose()
