"""Chroma persistent-client wrapper for the rulebook corpus.

One global collection named `rulebooks` under `<data_dir>/chroma/rulebooks/`.
Matches the CLAUDE.md rule: rulebooks are shared across campaigns, unlike
per-campaign world lore (M6+).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import chromadb

__all__ = ["RulebookStore"]


class RulebookStore:
    """Thin wrapper around `chromadb.PersistentClient` for rulebook chunks.

    Instantiate via `RulebookStore.open(data_dir)`. The persistent client
    lazily creates the collection on first access; repeat calls with the
    same `data_dir` reuse the existing index.
    """

    _COLLECTION_NAME = "rulebooks"

    def __init__(self, client: Any, collection: Any) -> None:
        self._client = client
        self._collection = collection

    @classmethod
    def open(cls, data_dir: Path) -> RulebookStore:
        """Open (or create) the rulebook collection under `<data_dir>/chroma/rulebooks/`.

        The collection is configured for cosine distance so `query.py` can
        return a true cosine similarity score (1 - distance, bounded to
        [-1, 1]). Chroma sets the metric at collection creation; reopening
        an existing L2 collection with this metadata is a no-op.
        """
        chroma_dir = data_dir / "chroma" / "rulebooks"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_or_create_collection(
            name=cls._COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        return cls(client, collection)

    def upsert(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=list(ids),
            embeddings=[list(e) for e in embeddings],
            documents=list(documents),
            metadatas=list(metadatas),
        )

    def query(
        self,
        *,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the raw Chroma `query` result for one query vector."""
        return cast(
            dict[str, Any],
            self._collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                where=where,
            ),
        )

    def delete_by_book(self, book: str) -> None:
        """Remove all chunks whose metadata `book == book`. No-op if no match."""
        self._collection.delete(where={"book": book})

    def count(self) -> int:
        return int(self._collection.count())

    def get_book_file_hash(self, book: str) -> str | None:
        """Return the `file_hash` stamped on this book's chunks, or None.

        None is returned when:
        - No chunks exist for `book` (book never ingested), or
        - Chunks exist but none have `file_hash` metadata (legacy chunks
          from before this feature existed).

        Implementation: scan up to `limit` chunks for `book` and return
        the first `file_hash` found. This tolerates mixed state (some
        chunks with hash, some without — e.g. a partial re-ingest after
        the feature shipped). Pre-filtering via Chroma `where` on
        `file_hash` would be nicer but Chroma's operator semantics on
        missing fields are inconsistent across versions, so we scan.
        """
        result = self._collection.get(
            where={"book": book},
            limit=200,
            include=["metadatas"],
        )
        metadatas = result.get("metadatas") or []
        for m in metadatas:
            stored = m.get("file_hash")
            if stored:
                return str(stored)
        return None
