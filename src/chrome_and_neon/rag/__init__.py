"""RAG ingest + query. Public API is populated as each module lands.

See `chrome_and_neon/rag/embedder.py`, `chunker.py`, `store.py`, `ingest.py`,
`query.py`. Agents do not import from here in M4 — library-only milestone.
"""

from __future__ import annotations

from chrome_and_neon.rag.embedder import Embedder, OllamaEmbedder, StubEmbedder

__all__ = ["Embedder", "OllamaEmbedder", "StubEmbedder"]
