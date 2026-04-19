"""RAG ingest + query. Public API is populated as each module lands.

See `chrome_and_neon/rag/embedder.py`, `chunker.py`, `store.py`, `ingest.py`,
`query.py`. Agents do not import from here in M4 — library-only milestone.
"""

from __future__ import annotations

from chrome_and_neon.rag.chunker import RawChunk, chunk_pdf
from chrome_and_neon.rag.embedder import Embedder, OllamaEmbedder, StubEmbedder
from chrome_and_neon.rag.ingest import (
    BookContentChangedError,
    ChunkMetadata,
    ChunkType,
    IngestReport,
    ingest_pdf,
)
from chrome_and_neon.rag.query import Citation, query
from chrome_and_neon.rag.store import RulebookStore

__all__ = [
    "BookContentChangedError",
    "ChunkMetadata",
    "ChunkType",
    "Citation",
    "Embedder",
    "IngestReport",
    "OllamaEmbedder",
    "RawChunk",
    "RulebookStore",
    "StubEmbedder",
    "chunk_pdf",
    "ingest_pdf",
    "query",
]
