"""Tests for chrome_and_neon.memory.character."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.memory import character
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord
from chrome_and_neon.state.repo import create_campaign

SLUG = "neon-dreams"
NAME = "Neon Dreams"


def _fixed_ts() -> datetime:
    return datetime(2026, 4, 19, 12, 0, 0, tzinfo=UTC)


class TestWriteObservation:
    def test_write_persists_to_both_stores(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            chroma_id = character.write_observation(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                npc_id="maya-chen",
                scene_id=5,
                observation_kind="about_pc",
                observation_text="Watson tipped well and didn't haggle on the cyberarm.",
                created_at=_fixed_ts(),
            )
            with SASession(engine) as db:
                rows = list(
                    db.scalars(select(MemoryRecord).where(MemoryRecord.chroma_id == chroma_id))
                )
            assert len(rows) == 1
            mirror = rows[0]
            assert mirror.memory_type == "npc"
            assert mirror.npc_id == "maya-chen"
            assert mirror.scene_id == 5
            assert mirror.observation_kind == "about_pc"
            assert store.count_npc() == 1
        finally:
            engine.dispose()

    def test_write_returns_deterministic_id_for_same_npc_and_text(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            first = character.write_observation(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                npc_id="maya-chen",
                scene_id=5,
                observation_kind="about_pc",
                observation_text="Watson tipped well.",
                created_at=_fixed_ts(),
            )
            second = character.write_observation(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                npc_id="maya-chen",
                scene_id=5,
                observation_kind="about_pc",
                observation_text="Watson tipped well.",
                created_at=_fixed_ts(),
            )
            assert first == second
            # Second write should be an idempotent no-op on both stores.
            assert store.count_npc() == 1
        finally:
            engine.dispose()

    def test_subject_duplicates_npc_id_on_sqlite_row(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            chroma_id = character.write_observation(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                npc_id="maya-chen",
                scene_id=5,
                observation_kind="about_pc",
                observation_text="Watson tipped well.",
                created_at=_fixed_ts(),
            )
            with SASession(engine) as db:
                mirror = db.scalars(
                    select(MemoryRecord).where(MemoryRecord.chroma_id == chroma_id)
                ).one()
            assert mirror.subject == "maya-chen"
            assert mirror.npc_id == "maya-chen"
        finally:
            engine.dispose()


class TestQuery:
    def test_query_filters_by_npc_id(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            character.write_observation(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                npc_id="maya-chen",
                scene_id=5,
                observation_kind="about_pc",
                observation_text="Maya observation: Watson tipped well.",
                created_at=_fixed_ts(),
            )
            character.write_observation(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                npc_id="kai-rho",
                scene_id=5,
                observation_kind="about_pc",
                observation_text="Kai observation: Watson asked too many questions.",
                created_at=_fixed_ts(),
            )
            cites = character.query(
                "anything",
                "maya-chen",
                top_k=10,
                embedder=embedder,
                store=store,
            )
            assert len(cites) == 1
            assert cites[0].text == "Maya observation: Watson tipped well."
            assert cites[0].memory_type == "npc"
        finally:
            engine.dispose()
