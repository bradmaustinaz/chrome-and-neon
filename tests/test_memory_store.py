"""Tests for chrome_and_neon.memory.store."""

from __future__ import annotations

from pathlib import Path

from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.rag.embedder import StubEmbedder

SLUG = "neon-dreams"


def _base_metadata() -> dict[str, object]:
    return {
        "memory_type": "episodic",
        "campaign_slug": SLUG,
        "created_at_iso": "2026-04-19T00:00:00+00:00",
        "embedding_model": "stub",
    }


class TestOpen:
    def test_open_creates_chroma_dir(self, tmp_path: Path) -> None:
        CampaignMemoryStore.open(tmp_path, SLUG)
        assert (tmp_path / "campaigns" / SLUG / "chroma").is_dir()

    def test_open_creates_three_collections(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        assert store.count_episodic() == 0
        assert store.count_semantic() == 0
        assert store.count_npc() == 0

    def test_open_twice_reuses_store(self, tmp_path: Path) -> None:
        store1 = CampaignMemoryStore.open(tmp_path, SLUG)
        vec = StubEmbedder(dim=16).embed_batch(["hi"])
        store1.upsert_episodic(
            ids=["a"],
            embeddings=vec,
            documents=["hi"],
            metadatas=[_base_metadata()],
        )
        store2 = CampaignMemoryStore.open(tmp_path, SLUG)
        assert store2.count_episodic() == 1


class TestUpsertAndQuery:
    def test_upsert_and_query_episodic(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["first episodic", "second episodic"])
        store.upsert_episodic(
            ids=["ep1", "ep2"],
            embeddings=vecs,
            documents=["first episodic", "second episodic"],
            metadatas=[_base_metadata(), _base_metadata()],
        )
        assert store.count_episodic() == 2

        q = store.query_episodic(embedding=vecs[0], top_k=2)
        returned_ids = q["ids"][0]
        assert returned_ids[0] == "ep1"

    def test_upsert_and_query_semantic(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["first fact", "second fact"])
        md = {**_base_metadata(), "memory_type": "semantic"}
        store.upsert_semantic(
            ids=["sem1", "sem2"],
            embeddings=vecs,
            documents=["first fact", "second fact"],
            metadatas=[md, md],
        )
        assert store.count_semantic() == 2

        q = store.query_semantic(embedding=vecs[1], top_k=2)
        returned_ids = q["ids"][0]
        assert returned_ids[0] == "sem2"

    def test_upsert_and_query_npc(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["first obs", "second obs"])
        md = {**_base_metadata(), "memory_type": "npc", "npc_id": "maya-chen"}
        store.upsert_npc(
            ids=["npc1", "npc2"],
            embeddings=vecs,
            documents=["first obs", "second obs"],
            metadatas=[md, md],
        )
        assert store.count_npc() == 2

        q = store.query_npc(embedding=vecs[0], top_k=2)
        returned_ids = q["ids"][0]
        assert returned_ids[0] == "npc1"

    def test_upsert_empty_is_noop(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        store.upsert_episodic(ids=[], embeddings=[], documents=[], metadatas=[])
        assert store.count_episodic() == 0

    def test_upsert_is_idempotent_on_same_id(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["a"])
        store.upsert_episodic(
            ids=["same-id"],
            embeddings=vecs,
            documents=["a"],
            metadatas=[_base_metadata()],
        )
        store.upsert_episodic(
            ids=["same-id"],
            embeddings=vecs,
            documents=["a updated"],
            metadatas=[_base_metadata()],
        )
        assert store.count_episodic() == 1


class TestCollectionsAreIsolated:
    def test_upsert_to_episodic_does_not_leak_to_semantic(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["one", "two"])
        store.upsert_episodic(
            ids=["ep1", "ep2"],
            embeddings=vecs,
            documents=["one", "two"],
            metadatas=[_base_metadata(), _base_metadata()],
        )
        assert store.count_episodic() == 2
        assert store.count_semantic() == 0
        assert store.count_npc() == 0


class TestMetadataFiltering:
    def test_npc_query_with_where_filter(self, tmp_path: Path) -> None:
        store = CampaignMemoryStore.open(tmp_path, SLUG)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["maya obs", "kai obs", "maya obs 2"])
        base = {**_base_metadata(), "memory_type": "npc"}
        store.upsert_npc(
            ids=["n1", "n2", "n3"],
            embeddings=vecs,
            documents=["maya obs", "kai obs", "maya obs 2"],
            metadatas=[
                {**base, "npc_id": "maya-chen"},
                {**base, "npc_id": "kai-rho"},
                {**base, "npc_id": "maya-chen"},
            ],
        )
        assert store.count_npc() == 3

        q = store.query_npc(embedding=vecs[0], top_k=10, where={"npc_id": "maya-chen"})
        returned_ids = set(q["ids"][0])
        assert returned_ids == {"n1", "n3"}
