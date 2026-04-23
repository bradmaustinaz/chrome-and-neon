"""Tests for chrome_and_neon.memory.semantic."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.memory import semantic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord
from chrome_and_neon.state.repo import create_campaign

SLUG = "neon-dreams"
NAME = "Neon Dreams"


def _fixed_ts() -> datetime:
    return datetime(2026, 4, 19, 12, 0, 0, tzinfo=UTC)


class TestWriteFact:
    def test_write_persists_to_both_stores(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            chroma_id = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=3,
                source_turn_id=7,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
                created_at=_fixed_ts(),
            )
            with SASession(engine) as db:
                rows = list(
                    db.scalars(select(MemoryRecord).where(MemoryRecord.chroma_id == chroma_id))
                )
            assert len(rows) == 1
            mirror = rows[0]
            assert mirror.memory_type == "semantic"
            assert mirror.subject == "Maya Chen"
            assert mirror.fact_category == "npc"
            assert mirror.scene_id == 3
            assert store.count_semantic() == 1
        finally:
            engine.dispose()

    def test_write_returns_deterministic_id_for_same_subject_and_text(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            first = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=3,
                source_turn_id=7,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
                created_at=_fixed_ts(),
            )
            second = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=9,  # different scene — id should still match
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
                created_at=_fixed_ts(),
            )
            assert first == second
        finally:
            engine.dispose()

    def test_write_different_text_same_subject_different_id(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            first = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=3,
                source_turn_id=7,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic on Heywood 3rd.",
                created_at=_fixed_ts(),
            )
            second = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=3,
                source_turn_id=7,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen owes Watson a favor.",
                created_at=_fixed_ts(),
            )
            assert first != second
            assert store.count_semantic() == 2
        finally:
            engine.dispose()


class TestSupersedeFact:
    def test_supersede_updates_sqlite_and_chroma_metadata(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            id_a = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen works out of Heywood.",
                created_at=_fixed_ts(),
            )
            id_b = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=2,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen now works out of Watson.",
                created_at=_fixed_ts(),
            )
            semantic.supersede_fact(
                engine=engine,
                store=store,
                old_chroma_id=id_a,
                new_chroma_id=id_b,
            )
            # SQLite side.
            with SASession(engine) as db:
                mirror_a = db.scalars(
                    select(MemoryRecord).where(MemoryRecord.chroma_id == id_a)
                ).one()
            assert mirror_a.superseded_by_id == id_b
            # Chroma side.
            raw = store._semantic.get(ids=[id_a], include=["metadatas"])
            chroma_meta = (raw.get("metadatas") or [{}])[0]
            assert chroma_meta.get("superseded_by_id") == id_b
        finally:
            engine.dispose()

    def test_supersede_hides_old_fact_from_query(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            id_a = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen works out of Heywood.",
                created_at=_fixed_ts(),
            )
            id_b = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=2,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen now works out of Watson.",
                created_at=_fixed_ts(),
            )
            semantic.supersede_fact(
                engine=engine,
                store=store,
                old_chroma_id=id_a,
                new_chroma_id=id_b,
            )
            cites = semantic.query(
                "Where does Maya Chen work?",
                top_k=10,
                embedder=embedder,
                store=store,
            )
            returned_texts = {c.text for c in cites}
            assert "Maya Chen now works out of Watson." in returned_texts
            assert "Maya Chen works out of Heywood." not in returned_texts
        finally:
            engine.dispose()

    def test_supersede_raises_on_missing_old_id(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        try:
            with pytest.raises(ValueError):
                semantic.supersede_fact(
                    engine=engine,
                    store=store,
                    old_chroma_id="nonexistent-id",
                    new_chroma_id="also-nonexistent",
                )
        finally:
            engine.dispose()


class TestQuery:
    def test_query_returns_written_fact(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic.",
                created_at=_fixed_ts(),
            )
            cites = semantic.query(
                "Maya Chen runs the ripperdoc clinic.",
                top_k=5,
                embedder=embedder,
                store=store,
            )
            assert len(cites) == 1
            assert cites[0].text == "Maya Chen runs the ripperdoc clinic."
            assert cites[0].subject == "Maya Chen"
            assert cites[0].memory_type == "semantic"
        finally:
            engine.dispose()

    def test_query_filters_by_subject(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya Chen runs the ripperdoc clinic.",
                created_at=_fixed_ts(),
            )
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Kai Rho",
                fact_category="npc",
                fact_text="Kai Rho runs a dive bar in Watson.",
                created_at=_fixed_ts(),
            )
            cites = semantic.query(
                "anything",
                top_k=10,
                subject="Maya Chen",
                embedder=embedder,
                store=store,
            )
            assert len(cites) == 1
            assert cites[0].subject == "Maya Chen"
            assert cites[0].text == "Maya Chen runs the ripperdoc clinic."
        finally:
            engine.dispose()


class TestQueryBySubjects:
    """M7.5: metadata-only retrieval by exact subject match.

    Unlike `query(text, subject=...)` which still requires vector similarity,
    `query_by_subjects(subjects)` is a deterministic metadata fetch so dossier
    facts flow into canon regardless of how the scene text seeds retrieval.
    """

    def _seed(self, tmp_path: Path) -> tuple[object, CampaignMemoryStore, StubEmbedder]:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        return engine, store, embedder

    def test_returns_all_facts_for_single_subject(self, tmp_path: Path) -> None:
        engine, store, embedder = self._seed(tmp_path)
        try:
            for text in (
                "Maya Chen has a Militech cyberarm.",
                "Maya Chen works out of The Afterlife.",
                "Maya Chen uses she/her pronouns.",
            ):
                semantic.write_fact(
                    engine=engine,
                    store=store,
                    embedder=embedder,
                    campaign_slug=SLUG,
                    source_scene_id=1,
                    source_turn_id=None,
                    subject="Maya Chen",
                    fact_category="npc",
                    fact_text=text,
                    created_at=_fixed_ts(),
                )
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Kai Rho",
                fact_category="npc",
                fact_text="Kai Rho is 17 and lives in the Watson stacks.",
                created_at=_fixed_ts(),
            )
            cites = semantic.query_by_subjects(["Maya Chen"], store=store)
            texts = {c.text for c in cites}
            assert len(cites) == 3
            assert "Maya Chen has a Militech cyberarm." in texts
            assert "Maya Chen works out of The Afterlife." in texts
            assert "Maya Chen uses she/her pronouns." in texts
        finally:
            engine.dispose()

    def test_returns_union_across_multiple_subjects(self, tmp_path: Path) -> None:
        engine, store, embedder = self._seed(tmp_path)
        try:
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya fact.",
                created_at=_fixed_ts(),
            )
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Kai Rho",
                fact_category="npc",
                fact_text="Kai fact.",
                created_at=_fixed_ts(),
            )
            semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Night City",
                fact_category="location",
                fact_text="NC fact.",
                created_at=_fixed_ts(),
            )
            cites = semantic.query_by_subjects(["Maya Chen", "Kai Rho"], store=store)
            texts = {c.text for c in cites}
            assert texts == {"Maya fact.", "Kai fact."}
        finally:
            engine.dispose()

    def test_returns_empty_for_unseeded_subjects(self, tmp_path: Path) -> None:
        engine, store, _embedder = self._seed(tmp_path)
        try:
            cites = semantic.query_by_subjects(["Nobody"], store=store)
            assert cites == []
        finally:
            engine.dispose()

    def test_empty_input_returns_empty(self, tmp_path: Path) -> None:
        engine, store, _ = self._seed(tmp_path)
        try:
            assert semantic.query_by_subjects([], store=store) == []
        finally:
            engine.dispose()

    def test_filters_out_superseded_facts(self, tmp_path: Path) -> None:
        engine, store, embedder = self._seed(tmp_path)
        try:
            old_id = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=1,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya lives in Heywood.",
                created_at=_fixed_ts(),
            )
            new_id = semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                source_scene_id=2,
                source_turn_id=None,
                subject="Maya Chen",
                fact_category="npc",
                fact_text="Maya lives in Watson.",
                created_at=_fixed_ts(),
            )
            semantic.supersede_fact(
                engine=engine,
                store=store,
                old_chroma_id=old_id,
                new_chroma_id=new_id,
            )
            cites = semantic.query_by_subjects(["Maya Chen"], store=store)
            assert len(cites) == 1
            assert cites[0].text == "Maya lives in Watson."
        finally:
            engine.dispose()
