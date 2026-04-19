"""Tests for chrome_and_neon.rag.store."""

from __future__ import annotations

from pathlib import Path

from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.rag.store import RulebookStore


class TestRulebookStoreOpen:
    def test_open_creates_chroma_dir(self, tmp_path: Path) -> None:
        RulebookStore.open(tmp_path)
        assert (tmp_path / "chroma" / "rulebooks").is_dir()

    def test_open_twice_reuses_collection(self, tmp_path: Path) -> None:
        store1 = RulebookStore.open(tmp_path)
        vec = StubEmbedder(dim=16).embed_batch(["hi"])
        store1.upsert(
            ids=["a"],
            embeddings=vec,
            documents=["hi"],
            metadatas=[{"book": "X", "page": 1, "chunk_type": "rules"}],
        )
        store2 = RulebookStore.open(tmp_path)
        assert store2.count() == 1


class TestUpsertAndQuery:
    def test_upsert_then_query_returns_nearest(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["first document", "second document"])
        store.upsert(
            ids=["id1", "id2"],
            embeddings=vecs,
            documents=["first document", "second document"],
            metadatas=[
                {"book": "X", "page": 1, "chunk_type": "rules"},
                {"book": "X", "page": 2, "chunk_type": "rules"},
            ],
        )
        assert store.count() == 2

        # Query with the exact embedding of id1 — must return id1 first.
        q = store.query(embedding=vecs[0], top_k=2)
        returned_ids = q["ids"][0]
        assert returned_ids[0] == "id1"

    def test_upsert_is_idempotent_on_same_ids(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["a"])
        store.upsert(
            ids=["same-id"],
            embeddings=vecs,
            documents=["a"],
            metadatas=[{"book": "X", "page": 1, "chunk_type": "rules"}],
        )
        store.upsert(
            ids=["same-id"],
            embeddings=vecs,
            documents=["a updated"],
            metadatas=[{"book": "X", "page": 1, "chunk_type": "rules"}],
        )
        assert store.count() == 1

    def test_upsert_empty_is_noop(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        store.upsert(ids=[], embeddings=[], documents=[], metadatas=[])
        assert store.count() == 0


class TestDeleteByBook:
    def test_delete_removes_only_matching_book(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        vecs = embedder.embed_batch(["a", "b", "c"])
        store.upsert(
            ids=["1", "2", "3"],
            embeddings=vecs,
            documents=["a", "b", "c"],
            metadatas=[
                {"book": "X", "page": 1, "chunk_type": "rules"},
                {"book": "X", "page": 2, "chunk_type": "rules"},
                {"book": "Y", "page": 1, "chunk_type": "rules"},
            ],
        )
        store.delete_by_book("X")
        assert store.count() == 1

    def test_delete_missing_book_is_noop(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        store.delete_by_book("NotThere")  # must not raise
        assert store.count() == 0


class TestGetBookFileHash:
    def test_returns_none_when_book_missing(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        assert store.get_book_file_hash("Nowhere") is None

    def test_returns_none_when_chunks_lack_file_hash_metadata(
        self, tmp_path: Path
    ) -> None:
        """Legacy chunks ingested before file_hash existed must not error."""
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        store.upsert(
            ids=["a"],
            embeddings=embedder.embed_batch(["x"]),
            documents=["x"],
            metadatas=[{"book": "Legacy", "page": 1, "chunk_type": "rules"}],
        )
        assert store.get_book_file_hash("Legacy") is None

    def test_returns_stored_hash(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        store.upsert(
            ids=["a", "b"],
            embeddings=embedder.embed_batch(["x", "y"]),
            documents=["x", "y"],
            metadatas=[
                {
                    "book": "Core",
                    "page": 1,
                    "chunk_type": "rules",
                    "file_hash": "deadbeef" * 2,
                },
                {
                    "book": "Core",
                    "page": 2,
                    "chunk_type": "rules",
                    "file_hash": "deadbeef" * 2,
                },
            ],
        )
        assert store.get_book_file_hash("Core") == "deadbeef" * 2

    def test_different_books_isolated(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        store.upsert(
            ids=["a", "b"],
            embeddings=embedder.embed_batch(["x", "y"]),
            documents=["x", "y"],
            metadatas=[
                {"book": "A", "page": 1, "chunk_type": "rules", "file_hash": "aaaa"},
                {"book": "B", "page": 1, "chunk_type": "rules", "file_hash": "bbbb"},
            ],
        )
        assert store.get_book_file_hash("A") == "aaaa"
        assert store.get_book_file_hash("B") == "bbbb"
