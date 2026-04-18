"""Chroma persistent-client wrapper for the rulebook corpus.

One global collection named `rulebooks` under `<data_dir>/chroma/rulebooks/`.
Matches the CLAUDE.md rule: rulebooks are shared across campaigns, unlike
per-campaign world lore (M6+).
"""

from __future__ import annotations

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
        """Open (or create) the rulebook collection under `<data_dir>/chroma/rulebooks/`."""
        chroma_dir = data_dir / "chroma" / "rulebooks"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_or_create_collection(name=cls._COLLECTION_NAME)
        return cls(client, collection)

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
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
