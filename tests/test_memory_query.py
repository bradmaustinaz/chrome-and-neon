"""Tests for chrome_and_neon.memory.query."""

from __future__ import annotations

from pathlib import Path

import pytest

from chrome_and_neon.memory.query import (
    MemoryCitation,
    query_episodic,
    query_npc,
    query_semantic,
)
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.rag.embedder import StubEmbedder

SLUG = "neon-dreams"


def _episodic_meta(
    *,
    scene_id: int = 1,
    session_id: int = 1,
    turn_id_first: int = -1,
    turn_id_last: int = -1,
    kind: str = "scene_summary",
    created_at_iso: str = "2026-04-19T00:00:00+00:00",
) -> dict[str, object]:
    return {
        "memory_type": "episodic",
        "campaign_slug": SLUG,
        "created_at_iso": created_at_iso,
        "embedding_model": "stub",
        "session_id": session_id,
        "scene_id": scene_id,
        "turn_id_first": turn_id_first,
        "turn_id_last": turn_id_last,
        "kind": kind,
    }


def _semantic_meta(
    *,
    subject: str,
    source_scene_id: int = 1,
    source_turn_id: int = -1,
    fact_category: str = "npc",
    superseded_by_id: str = "",
    created_at_iso: str = "2026-04-19T00:00:00+00:00",
) -> dict[str, object]:
    return {
        "memory_type": "semantic",
        "campaign_slug": SLUG,
        "created_at_iso": created_at_iso,
        "embedding_model": "stub",
        "source_scene_id": source_scene_id,
        "source_turn_id": source_turn_id,
        "fact_category": fact_category,
        "subject": subject,
        "superseded_by_id": superseded_by_id,
    }


def _npc_meta(
    *,
    npc_id: str,
    scene_id: int = 1,
    observation_kind: str = "about_pc",
    created_at_iso: str = "2026-04-19T00:00:00+00:00",
) -> dict[str, object]:
    return {
        "memory_type": "npc",
        "campaign_slug": SLUG,
        "created_at_iso": created_at_iso,
        "embedding_model": "stub",
        "npc_id": npc_id,
        "scene_id": scene_id,
        "observation_kind": observation_kind,
    }


class TestMemoryCitation:
    def test_citation_is_frozen(self) -> None:
        c = MemoryCitation(
            text="x",
            memory_type="episodic",
            chroma_id="ep_test_0001",
            scene_id=1,
            turn_id_first=None,
            turn_id_last=None,
            subject=None,
            created_at_iso="2026-04-19T00:00:00+00:00",
            score=0.5,
        )
        assert MemoryCitation.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            c.text = "y"  # type: ignore[misc]


class TestQueryEpisodic:
    def test_query_returns_empty_for_blank_text(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        assert query_episodic("", top_k=5, embedder=embedder, store=store) == []
        assert query_episodic("   ", top_k=5, embedder=embedder, store=store) == []

    def test_query_returns_sorted_by_score_desc(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        texts = ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]
        vecs = embedder.embed_batch(texts)
        store.upsert_episodic(
            ids=["ep1", "ep2", "ep3"],
            embeddings=vecs,
            documents=texts,
            metadatas=[
                _episodic_meta(scene_id=1),
                _episodic_meta(scene_id=2),
                _episodic_meta(scene_id=3),
            ],
        )
        cites = query_episodic("alpha beta gamma", top_k=3, embedder=embedder, store=store)
        assert len(cites) == 3
        scores = [c.score for c in cites]
        assert scores == sorted(scores, reverse=True)
        # Exact-text match should have the highest score.
        assert cites[0].text == "alpha beta gamma"

    def test_query_maps_sentinel_turn_ids_to_none(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["only record"])
        store.upsert_episodic(
            ids=["ep1"],
            embeddings=vecs,
            documents=["only record"],
            metadatas=[_episodic_meta(turn_id_first=-1, turn_id_last=-1)],
        )
        cites = query_episodic("only record", top_k=1, embedder=embedder, store=store)
        assert len(cites) == 1
        assert cites[0].turn_id_first is None
        assert cites[0].turn_id_last is None

    def test_query_preserves_real_turn_ids(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["one record"])
        store.upsert_episodic(
            ids=["ep1"],
            embeddings=vecs,
            documents=["one record"],
            metadatas=[_episodic_meta(turn_id_first=10, turn_id_last=15)],
        )
        cites = query_episodic("one record", top_k=1, embedder=embedder, store=store)
        assert len(cites) == 1
        assert cites[0].turn_id_first == 10
        assert cites[0].turn_id_last == 15
        assert cites[0].memory_type == "episodic"


class TestQuerySemantic:
    def test_query_returns_matching_records(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        texts = ["maya owes a favor", "kai runs a bar"]
        vecs = embedder.embed_batch(texts)
        store.upsert_semantic(
            ids=["s1", "s2"],
            embeddings=vecs,
            documents=texts,
            metadatas=[
                _semantic_meta(subject="Maya"),
                _semantic_meta(subject="Kai"),
            ],
        )
        cites = query_semantic("maya owes a favor", top_k=5, embedder=embedder, store=store)
        assert len(cites) == 2
        assert cites[0].text == "maya owes a favor"
        assert cites[0].memory_type == "semantic"
        assert cites[0].subject == "Maya"

    def test_query_filters_by_subject_when_provided(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        texts = ["fact one about maya", "fact two about kai", "fact three about maya"]
        vecs = embedder.embed_batch(texts)
        store.upsert_semantic(
            ids=["s1", "s2", "s3"],
            embeddings=vecs,
            documents=texts,
            metadatas=[
                _semantic_meta(subject="Maya"),
                _semantic_meta(subject="Kai"),
                _semantic_meta(subject="Maya"),
            ],
        )
        cites = query_semantic("anything", top_k=10, subject="Maya", embedder=embedder, store=store)
        assert len(cites) == 2
        assert all(c.subject == "Maya" for c in cites)
        returned_texts = {c.text for c in cites}
        assert returned_texts == {"fact one about maya", "fact three about maya"}

    def test_query_filters_out_superseded_facts(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        # Fact A is marked superseded by fact B; only B should be returned.
        texts = ["fact a about maya", "fact b about maya"]
        vecs = embedder.embed_batch(texts)
        store.upsert_semantic(
            ids=["sA", "sB"],
            embeddings=vecs,
            documents=texts,
            metadatas=[
                _semantic_meta(
                    subject="Maya",
                    superseded_by_id="sB",
                    created_at_iso="2026-04-18T00:00:00+00:00",
                ),
                _semantic_meta(
                    subject="Maya",
                    superseded_by_id="",
                    created_at_iso="2026-04-19T00:00:00+00:00",
                ),
            ],
        )
        cites = query_semantic("fact about maya", top_k=10, embedder=embedder, store=store)
        returned_texts = {c.text for c in cites}
        assert "fact b about maya" in returned_texts
        assert "fact a about maya" not in returned_texts


class TestQueryNpc:
    def test_query_requires_npc_id(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        # Blank npc_id short-circuits before any store access.
        assert query_npc("something", "", top_k=5, embedder=embedder, store=store) == []
        assert query_npc("something", "   ", top_k=5, embedder=embedder, store=store) == []
        # Blank text also short-circuits.
        assert query_npc("", "maya-chen", top_k=5, embedder=embedder, store=store) == []

    def test_query_filters_by_npc_id(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        texts = ["maya obs 1", "kai obs", "maya obs 2"]
        vecs = embedder.embed_batch(texts)
        store.upsert_npc(
            ids=["n1", "n2", "n3"],
            embeddings=vecs,
            documents=texts,
            metadatas=[
                _npc_meta(npc_id="maya-chen"),
                _npc_meta(npc_id="kai-rho"),
                _npc_meta(npc_id="maya-chen"),
            ],
        )
        cites = query_npc("anything", "maya-chen", top_k=10, embedder=embedder, store=store)
        returned_texts = {c.text for c in cites}
        assert returned_texts == {"maya obs 1", "maya obs 2"}
        assert all(c.memory_type == "npc" for c in cites)
