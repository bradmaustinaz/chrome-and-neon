"""Facade for the episodic memory store.

Episodic records are scene summaries emitted by the summarizer at
scene-end. Write path: SQLite mirror first (via `state.repo`), then
Chroma upsert (via `CampaignMemoryStore`). Read path: delegate to
`memory.query.query_episodic`.

This is the thin layer the summarizer writer (A9) and the orchestrator's
memory-query closure (D13) will call.
"""

from __future__ import annotations

import contextlib
from datetime import datetime
from typing import Literal

from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError

from chrome_and_neon.memory.ids import make_memory_id
from chrome_and_neon.memory.query import MemoryCitation, query_episodic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.types import MemoryRecordType
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.state.repo import record_memory_record

__all__ = ["query", "write_scene_summary"]


def write_scene_summary(
    *,
    engine: Engine,
    store: CampaignMemoryStore,
    embedder: Embedder,
    campaign_slug: str,
    session_id: int,
    scene_id: int,
    turn_id_first: int,
    turn_id_last: int,
    summary_text: str,
    created_at: datetime,
    kind: Literal["scene_summary", "scene_beat"] = "scene_summary",
) -> str:
    """Write one episodic memory record — SQLite first, then Chroma upsert.

    Returns the deterministic `chroma_id` (also the SQLite mirror key).

    Idempotent on same args: if the SQLite mirror already has this
    `chroma_id` (e.g. a replay after a Chroma failure), we swallow the
    `IntegrityError` and proceed to the Chroma upsert. Chroma's upsert
    semantics make the vector-side repeat a no-op.
    """
    chroma_id = make_memory_id(
        campaign_slug=campaign_slug,
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=[kind, str(scene_id), str(turn_id_first), str(turn_id_last)],
    )
    # SQLite mirror first — if Chroma write fails, the mirror is a
    # rebuild source. Reverse ordering would leave Chroma ahead of SQLite
    # on partial failure.
    #
    # `IntegrityError` suppression handles the replay case: mirror row
    # already exists (same chroma_id from a prior attempt, or a deliberate
    # re-emit of the same summary). We fall through to the Chroma upsert
    # so the vector side gets refreshed either way.
    with contextlib.suppress(IntegrityError):
        record_memory_record(
            engine,
            chroma_id=chroma_id,
            memory_type=MemoryRecordType.EPISODIC.value,
            campaign_slug=campaign_slug,
            session_id=session_id,
            scene_id=scene_id,
            turn_id_first=turn_id_first,
            turn_id_last=turn_id_last,
            subject=None,
            fact_category=None,
            observation_kind=None,
            npc_id=None,
            text=summary_text,
            embedding_model=_embedder_model_name(embedder),
        )
    [vec] = embedder.embed_batch([summary_text])
    meta: dict[str, object] = {
        "memory_type": MemoryRecordType.EPISODIC.value,
        "campaign_slug": campaign_slug,
        "created_at_iso": created_at.isoformat(),
        "embedding_model": _embedder_model_name(embedder),
        "session_id": session_id,
        "scene_id": scene_id,
        "turn_id_first": turn_id_first,
        "turn_id_last": turn_id_last,
        "kind": kind,
    }
    store.upsert_episodic(
        ids=[chroma_id],
        embeddings=[vec],
        documents=[summary_text],
        metadatas=[meta],
    )
    return chroma_id


def query(
    text: str,
    *,
    top_k: int = 5,
    embedder: Embedder,
    store: CampaignMemoryStore,
) -> list[MemoryCitation]:
    """Episodic memory search — forwards to `memory.query.query_episodic`."""
    return query_episodic(text, top_k=top_k, embedder=embedder, store=store)


def _embedder_model_name(embedder: Embedder) -> str:
    """Best-effort read of the embedder's model name.

    `OllamaEmbedder` has a `.model` attribute; `StubEmbedder` does not.
    Fall back to the class name rather than raising — the field is
    informational (captured on the SQLite mirror + Chroma metadata so
    we know which model produced a given vector).
    """
    model = getattr(embedder, "model", None)
    return str(model) if model else type(embedder).__name__
