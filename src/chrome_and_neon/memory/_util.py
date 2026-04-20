"""Shared helpers for the memory facade modules.

Package-private (leading underscore). Only `memory.episodic`, `memory.semantic`,
`memory.character`, and `memory.writer` should import from here.
"""

from __future__ import annotations

from sqlalchemy.exc import IntegrityError

from chrome_and_neon.rag.embedder import Embedder

__all__ = ["embedder_model_name", "is_chroma_id_unique_violation"]


def embedder_model_name(embedder: Embedder) -> str:
    """Best-effort read of the embedder's model name.

    `OllamaEmbedder` has a `.model` attribute; `StubEmbedder` does not.
    Fall back to the class name rather than raising — the field is
    informational (captured on the SQLite mirror + Chroma metadata so
    we know which model produced a given vector).
    """
    model = getattr(embedder, "model", None)
    return str(model) if model else type(embedder).__name__


def is_chroma_id_unique_violation(exc: IntegrityError) -> bool:
    """True iff the IntegrityError was raised by the `chroma_id` UNIQUE index.

    Used by facades to narrow the idempotent-replay `contextlib.suppress`
    so it only swallows the expected deterministic-id collision — not FK
    violations or future unique constraints.
    """
    orig = getattr(exc, "orig", None)
    msg = str(orig) if orig is not None else str(exc)
    # SQLite error text for a UNIQUE violation on the chroma_id column
    # looks like: "UNIQUE constraint failed: memory_record.chroma_id".
    return "memory_record.chroma_id" in msg
