"""Nearest-neighbor retrieval over the rulebook store.

`query()` takes text, embeds it, and asks Chroma for the top-k most
similar chunks. Filters by `chunk_type` (required) and optionally by
`book`. Returns `Citation` objects with both the chunk text and the
metadata (book / page / section) needed to cite the source.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast, get_args

from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.rag.ingest import ChunkType
from chrome_and_neon.rag.store import RulebookStore

__all__ = ["Citation", "query"]

_VALID_CHUNK_TYPES: frozenset[str] = frozenset(get_args(ChunkType))


@dataclass(frozen=True)
class Citation:
    """One retrieved chunk with source metadata and a similarity score."""

    text: str
    book: str
    page: int
    section: str
    chunk_type: ChunkType
    score: float  # cosine similarity; higher is better


def _build_where(
    chunk_types: Sequence[ChunkType],
    book: str | Sequence[str] | None,
) -> dict[str, Any]:
    """Compose a Chroma `where` filter from chunk_type + book selectors.

    Chroma requires `$and` when combining multiple top-level fields.
    """
    type_filter: dict[str, Any] = {"chunk_type": {"$in": list(chunk_types)}}
    if book is None:
        return type_filter
    books = [book] if isinstance(book, str) else list(book)
    book_filter = {"book": {"$in": books}}
    return {"$and": [type_filter, book_filter]}


def query(
    text: str,
    *,
    chunk_types: Sequence[ChunkType],
    top_k: int = 5,
    book: str | Sequence[str] | None = None,
    embedder: Embedder,
    store: RulebookStore,
) -> list[Citation]:
    """Retrieve the top-k most similar chunks for `text`.

    Args:
        text: Natural-language query.
        chunk_types: Non-empty list/tuple of `ChunkType`. Required — callers
            must be explicit about which corpus they're searching.
        top_k: Max number of citations to return.
        book: Optional book-name filter. Pass one string for a single book
            or a sequence for multiple.
        embedder: Any `Embedder`.
        store: A `RulebookStore` instance.

    Returns:
        `list[Citation]` sorted by `score` descending. Empty list if the
        query text is blank or no chunks match the filters.
    """
    if not text.strip():
        return []
    if not chunk_types:
        raise ValueError("chunk_types is required and must not be empty")

    [vec] = embedder.embed_batch([text])
    where = _build_where(chunk_types, book)
    raw = store.query(embedding=vec, top_k=top_k, where=where)

    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    citations: list[Citation] = []
    for _id, doc, meta, dist in zip(ids, docs, metas, dists, strict=True):
        raw_type = str(meta.get("chunk_type", ""))
        if raw_type not in _VALID_CHUNK_TYPES:
            # Stored metadata drifted from the Literal — skip rather than lie.
            continue
        citations.append(
            Citation(
                text=str(doc),
                book=str(meta.get("book", "")),
                page=int(meta.get("page", 0)),
                section=str(meta.get("section", "")),
                chunk_type=cast(ChunkType, raw_type),
                score=1.0 - float(dist),
            )
        )
    citations.sort(key=lambda c: c.score, reverse=True)
    return citations
