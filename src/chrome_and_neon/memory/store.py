"""Chroma persistent-client wrapper for per-campaign memory.

One Chroma dir per campaign at `<data_dir>/campaigns/<slug>/chroma/` with
three collections — `episodic`, `semantic`, `npc_memory` — created upfront
on `open()`:

- `episodic`    — scene summaries and per-turn observations.
- `semantic`    — canonical world facts (DM canon — validator treats as truth).
- `npc_memory`  — per-NPC observations, keyed by `npc_id` metadata filter.

Per CLAUDE.md: "One SQLite DB + one Chroma dir per campaign, under
`data/campaigns/<slug>/`. This is the backup unit."
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import chromadb

from chrome_and_neon.state.db import campaign_dir

__all__ = ["CampaignMemoryStore"]


class CampaignMemoryStore:
    """Per-campaign memory storage across three Chroma collections.

    Instantiate via `CampaignMemoryStore.open(data_dir, slug)`. All three
    collections are created upfront on open so that callers (and tests)
    can call `count_*()` or `query_*()` immediately. Reopening an existing
    campaign's store is a no-op — `get_or_create_collection` returns the
    existing handle.
    """

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    NPC = "npc_memory"

    def __init__(self, client: Any, episodic: Any, semantic: Any, npc: Any) -> None:
        self._client = client
        self._episodic = episodic
        self._semantic = semantic
        self._npc = npc

    @classmethod
    def open(cls, data_dir: Path, slug: str) -> CampaignMemoryStore:
        """Open/create the per-campaign Chroma dir and all three collections.

        Collections use cosine similarity so query callers can convert
        distance → similarity via `1 - distance`. Matches `RulebookStore`.
        """
        chroma_dir = campaign_dir(data_dir, slug) / "chroma"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(chroma_dir))
        episodic = client.get_or_create_collection(
            name=cls.EPISODIC, metadata={"hnsw:space": "cosine"}
        )
        semantic = client.get_or_create_collection(
            name=cls.SEMANTIC, metadata={"hnsw:space": "cosine"}
        )
        npc = client.get_or_create_collection(name=cls.NPC, metadata={"hnsw:space": "cosine"})
        return cls(client, episodic, semantic, npc)

    # --- write ---------------------------------------------------------

    def upsert_episodic(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
    ) -> None:
        """Upsert episodic records (scene summaries, per-turn observations)."""
        self._upsert(self._episodic, ids, embeddings, documents, metadatas)

    def upsert_semantic(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
    ) -> None:
        """Upsert semantic records (canonical world facts)."""
        self._upsert(self._semantic, ids, embeddings, documents, metadatas)

    def upsert_npc(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
    ) -> None:
        """Upsert per-NPC observations (keyed by `npc_id` metadata)."""
        self._upsert(self._npc, ids, embeddings, documents, metadatas)

    @staticmethod
    def _upsert(
        collection: Any,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
    ) -> None:
        if not ids:
            return
        collection.upsert(
            ids=list(ids),
            embeddings=[list(e) for e in embeddings],
            documents=list(documents),
            metadatas=list(metadatas),
        )

    # --- read ----------------------------------------------------------

    def query_episodic(
        self,
        *,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the raw Chroma `query` result from the episodic collection."""
        return self._query(self._episodic, embedding, top_k, where)

    def query_semantic(
        self,
        *,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the raw Chroma `query` result from the semantic collection."""
        return self._query(self._semantic, embedding, top_k, where)

    def query_npc(
        self,
        *,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the raw Chroma `query` result from the npc_memory collection."""
        return self._query(self._npc, embedding, top_k, where)

    @staticmethod
    def _query(
        collection: Any,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                where=where,
            ),
        )

    # --- counts (for tests + diagnostics) ------------------------------

    def count_episodic(self) -> int:
        """Number of records currently in the episodic collection."""
        return int(self._episodic.count())

    def count_semantic(self) -> int:
        """Number of records currently in the semantic collection."""
        return int(self._semantic.count())

    def count_npc(self) -> int:
        """Number of records currently in the npc_memory collection."""
        return int(self._npc.count())
