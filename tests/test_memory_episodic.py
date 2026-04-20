"""Tests for chrome_and_neon.memory.episodic."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.memory import episodic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord
from chrome_and_neon.state.repo import create_campaign

SLUG = "neon-dreams"
NAME = "Neon Dreams"


def _fixed_ts() -> datetime:
    return datetime(2026, 4, 19, 12, 0, 0, tzinfo=UTC)


class TestWriteSceneSummary:
    def test_write_persists_to_both_sqlite_and_chroma(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            chroma_id = episodic.write_scene_summary(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                summary_text="Watson meets Maya in the ripperdoc clinic.",
                created_at=_fixed_ts(),
            )
            # SQLite mirror has the row.
            with SASession(engine) as db:
                rows = list(
                    db.scalars(select(MemoryRecord).where(MemoryRecord.chroma_id == chroma_id))
                )
            assert len(rows) == 1
            mirror = rows[0]
            assert mirror.memory_type == "episodic"
            assert mirror.campaign_slug == SLUG
            assert mirror.session_id == 1
            assert mirror.scene_id == 5
            assert mirror.turn_id_first == 10
            assert mirror.turn_id_last == 20
            assert mirror.text == "Watson meets Maya in the ripperdoc clinic."
            # Chroma side count.
            assert store.count_episodic() == 1
        finally:
            engine.dispose()

    def test_write_returns_deterministic_id(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            first = episodic.write_scene_summary(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                summary_text="Same summary text.",
                created_at=_fixed_ts(),
            )
            # Second call with identical args. Id-generating seed is
            # (kind, scene_id, turn_id_first, turn_id_last) — does not
            # depend on summary_text or created_at, so a second write
            # with the same structural args should produce the same id.
            second = episodic.write_scene_summary(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                summary_text="Same summary text.",
                created_at=_fixed_ts(),
            )
            assert first == second
        finally:
            engine.dispose()

    def test_write_is_idempotent_on_same_seed(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            episodic.write_scene_summary(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                summary_text="Idempotent summary.",
                created_at=_fixed_ts(),
            )
            episodic.write_scene_summary(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                summary_text="Idempotent summary.",
                created_at=_fixed_ts(),
            )
            # Chroma upsert replaces rather than appending; SQLite mirror
            # INSERT throws IntegrityError which the facade swallows.
            assert store.count_episodic() == 1
            with SASession(engine) as db:
                rows = list(db.scalars(select(MemoryRecord)))
            assert len(rows) == 1
        finally:
            engine.dispose()


class TestQuery:
    def test_query_returns_written_record(self, tmp_path: Path) -> None:
        create_campaign(tmp_path, name=NAME)
        engine = open_engine(tmp_path, SLUG)
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        try:
            episodic.write_scene_summary(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=SLUG,
                session_id=1,
                scene_id=5,
                turn_id_first=10,
                turn_id_last=20,
                summary_text="Watson kicks down a door in Watson.",
                created_at=_fixed_ts(),
            )
            cites = episodic.query(
                "Watson kicks down a door in Watson.",
                top_k=5,
                embedder=embedder,
                store=store,
            )
            assert len(cites) == 1
            assert cites[0].text == "Watson kicks down a door in Watson."
            assert cites[0].memory_type == "episodic"
            assert cites[0].scene_id == 5
            assert cites[0].turn_id_first == 10
            assert cites[0].turn_id_last == 20
        finally:
            engine.dispose()
