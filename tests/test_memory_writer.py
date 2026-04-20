"""Tests for chrome_and_neon.memory.writer."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.memory import character, semantic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.writer import (
    NpcObservationInput,
    SemanticFactInput,
    WriteReport,
    apply_summarizer_response,
)
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord
from chrome_and_neon.state.repo import create_campaign

SLUG = "neon-dreams"
NAME = "Neon Dreams"


def _fixed_ts() -> datetime:
    return datetime(2026, 4, 19, 12, 0, 0, tzinfo=UTC)


class TestApplySummarizerResponse:
    def test_write_all_three_types(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            report = apply_summarizer_response(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                now=_fixed_ts(),
                episodic_summary="Watson meets Maya and Kai in the clinic.",
                semantic_facts=[
                    SemanticFactInput(
                        fact_text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
                        subject="Maya Chen",
                        fact_category="npc",
                    ),
                    SemanticFactInput(
                        fact_text="Kai Rho runs a dive bar in Watson.",
                        subject="Kai Rho",
                        fact_category="npc",
                    ),
                ],
                npc_observations=[
                    NpcObservationInput(
                        npc_id="maya-chen",
                        observation_text="Watson tipped well and didn't haggle.",
                        observation_kind="about_pc",
                    ),
                    NpcObservationInput(
                        npc_id="kai-rho",
                        observation_text="Watson asked too many questions.",
                        observation_kind="about_pc",
                    ),
                    NpcObservationInput(
                        npc_id="kai-rho",
                        observation_text="Watson left without ordering.",
                        observation_kind="about_pc",
                    ),
                ],
            )
            assert report == WriteReport(
                episodic_written=1,
                semantic_written=2,
                npc_written=3,
                superseded=0,
            )
            # SQLite mirror row count = 1 episodic + 2 semantic + 3 npc = 6.
            with SASession(engine) as db:
                rows = list(db.scalars(select(MemoryRecord)))
            assert len(rows) == 6
            # Chroma collection counts match.
            assert store.count_episodic() == 1
            assert store.count_semantic() == 2
            assert store.count_npc() == 3
        finally:
            engine.dispose()

    def test_write_empty_semantic_and_npc_lists(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            report = apply_summarizer_response(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                now=_fixed_ts(),
                episodic_summary="A quiet scene with no new facts or observations.",
                semantic_facts=[],
                npc_observations=[],
            )
            assert report == WriteReport(
                episodic_written=1,
                semantic_written=0,
                npc_written=0,
                superseded=0,
            )
            with SASession(engine) as db:
                rows = list(db.scalars(select(MemoryRecord)))
            assert len(rows) == 1
            assert store.count_episodic() == 1
            assert store.count_semantic() == 0
            assert store.count_npc() == 0
        finally:
            engine.dispose()

    def test_supersede_updates_superseded_count_and_marks_old_row(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            # First call: write F1 about Maya.
            apply_summarizer_response(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                now=_fixed_ts(),
                episodic_summary="Scene 5.",
                semantic_facts=[
                    SemanticFactInput(
                        fact_text="Maya works out of Heywood.",
                        subject="Maya",
                        fact_category="npc",
                    ),
                ],
                npc_observations=[],
            )
            # Find F1's id by subject.
            with SASession(engine) as db:
                f1 = db.scalars(
                    select(MemoryRecord).where(
                        MemoryRecord.memory_type == "semantic",
                        MemoryRecord.subject == "Maya",
                    )
                ).one()
            f1_id = f1.chroma_id
            assert f1.superseded_by_id is None

            # Second call: F2 supersedes F1.
            report = apply_summarizer_response(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=6,
                turn_id_first=21,
                turn_id_last=30,
                now=_fixed_ts(),
                episodic_summary="Scene 6.",
                semantic_facts=[
                    SemanticFactInput(
                        fact_text="Maya now works out of Watson.",
                        subject="Maya",
                        fact_category="npc",
                        supersedes_ids=[f1_id],
                    ),
                ],
                npc_observations=[],
            )
            assert report.superseded == 1
            assert report.semantic_written == 1
            # SQLite mirror: F1 is now superseded.
            with SASession(engine) as db:
                f1_after = db.scalars(
                    select(MemoryRecord).where(MemoryRecord.chroma_id == f1_id)
                ).one()
            assert f1_after.superseded_by_id is not None
            assert f1_after.superseded_by_id != ""
            # Query-side: only F2 is returned.
            cites = semantic.query(
                "Where does Maya work?",
                top_k=10,
                embedder=embedder,
                store=store,
            )
            returned_texts = {c.text for c in cites}
            assert "Maya now works out of Watson." in returned_texts
            assert "Maya works out of Heywood." not in returned_texts
        finally:
            engine.dispose()

    def test_supersede_raises_on_unknown_old_id(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            with pytest.raises(ValueError):
                apply_summarizer_response(
                    engine=engine,
                    store=store,
                    embedder=embedder,
                    campaign_slug=SLUG,
                    session_id=1,
                    scene_id=5,
                    turn_id_first=10,
                    turn_id_last=20,
                    now=_fixed_ts(),
                    episodic_summary="Scene 5.",
                    semantic_facts=[
                        SemanticFactInput(
                            fact_text="A fact that tries to supersede nothing real.",
                            subject="Ghost",
                            fact_category="npc",
                            supersedes_ids=["nonexistent-id"],
                        ),
                    ],
                    npc_observations=[],
                )
        finally:
            engine.dispose()

    def test_npc_observations_land_in_separate_npc_rows_per_npc(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            apply_summarizer_response(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                now=_fixed_ts(),
                episodic_summary="Two NPCs observed the PC.",
                semantic_facts=[],
                npc_observations=[
                    NpcObservationInput(
                        npc_id="maya",
                        observation_text="Watson tipped Maya well.",
                        observation_kind="about_pc",
                    ),
                    NpcObservationInput(
                        npc_id="dexter",
                        observation_text="Watson stiffed Dexter on a fixer fee.",
                        observation_kind="about_pc",
                    ),
                ],
            )
            assert store.count_npc() == 2
            maya_cites = character.query(
                "anything",
                "maya",
                top_k=10,
                embedder=embedder,
                store=store,
            )
            dexter_cites = character.query(
                "anything",
                "dexter",
                top_k=10,
                embedder=embedder,
                store=store,
            )
            assert len(maya_cites) == 1
            assert maya_cites[0].text == "Watson tipped Maya well."
            assert len(dexter_cites) == 1
            assert dexter_cites[0].text == "Watson stiffed Dexter on a fixer fee."
        finally:
            engine.dispose()

    def test_episodic_is_written_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Monkeypatch each facade module's write function via the writer's
        # local binding, recording call order. The writer imports the
        # facades as modules (`from chrome_and_neon.memory import ...`),
        # so we patch on the module objects the writer actually uses.
        from chrome_and_neon.memory import writer as writer_mod

        call_order: list[str] = []

        real_episodic = writer_mod.episodic.write_scene_summary
        real_semantic = writer_mod.semantic.write_fact
        real_character = writer_mod.character.write_observation

        def spy_episodic(*args: Any, **kwargs: Any) -> str:
            call_order.append("episodic")
            return real_episodic(*args, **kwargs)

        def spy_semantic(*args: Any, **kwargs: Any) -> str:
            call_order.append("semantic")
            return real_semantic(*args, **kwargs)

        def spy_character(*args: Any, **kwargs: Any) -> str:
            call_order.append("npc")
            return real_character(*args, **kwargs)

        monkeypatch.setattr(writer_mod.episodic, "write_scene_summary", spy_episodic)
        monkeypatch.setattr(writer_mod.semantic, "write_fact", spy_semantic)
        monkeypatch.setattr(writer_mod.character, "write_observation", spy_character)

        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            apply_summarizer_response(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                now=_fixed_ts(),
                episodic_summary="A scene summary.",
                semantic_facts=[
                    SemanticFactInput(
                        fact_text="One semantic fact.",
                        subject="Maya",
                        fact_category="npc",
                    ),
                ],
                npc_observations=[
                    NpcObservationInput(
                        npc_id="maya",
                        observation_text="One observation.",
                        observation_kind="about_pc",
                    ),
                ],
            )
            assert call_order == ["episodic", "semantic", "npc"]
        finally:
            engine.dispose()


class TestInputValidation:
    def test_semantic_fact_rejects_empty_text(self) -> None:
        with pytest.raises(ValidationError):
            SemanticFactInput(
                fact_text="",
                subject="Maya",
                fact_category="npc",
            )

    def test_npc_observation_rejects_invalid_npc_id_pattern(self) -> None:
        with pytest.raises(ValidationError):
            NpcObservationInput(
                npc_id="Bad ID!",
                observation_text="something",
                observation_kind="about_pc",
            )
