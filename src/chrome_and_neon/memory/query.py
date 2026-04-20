"""Nearest-neighbor retrieval over per-campaign memory stores.

Three query functions — one per collection — that embed the query text
and return `MemoryCitation` objects with the most similar records.

Mirrors `rag/query.py`'s shape: distance → similarity via `1 - distance`,
Chroma raw-dict unpacking, sorted by score descending.

Superseded semantic facts are filtered out at query time — callers never
see records whose `superseded_by_id` is a non-empty string. (The facts
remain in Chroma for audit and potential chain-walking in later work.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.types import MemoryRecordType
from chrome_and_neon.rag.embedder import Embedder

__all__ = [
    "MemoryCitation",
    "query_episodic",
    "query_npc",
    "query_semantic",
]


@dataclass(frozen=True)
class MemoryCitation:
    """One retrieved memory record with source metadata and similarity score.

    Fields mirror `rag.query.Citation` in spirit — text, metadata, score —
    but the metadata set is memory-shaped (scene_id, turn span, subject)
    rather than rulebook-shaped (book, page, section). This is NOT a
    subclass/discriminated variant of Citation — the two citation types
    are kept separate to avoid coupling the rulebook RAG to memory
    internals.
    """

    text: str
    memory_type: str  # "episodic" | "semantic" | "npc"
    scene_id: int | None
    turn_id_first: int | None  # None when not tied to a turn span
    turn_id_last: int | None  # None when not tied to a turn span
    subject: str | None
    created_at_iso: str
    score: float  # cosine similarity, 1 - distance


def query_episodic(
    text: str,
    *,
    top_k: int = 5,
    embedder: Embedder,
    store: CampaignMemoryStore,
) -> list[MemoryCitation]:
    """Retrieve the top-k most similar episodic memories for `text`."""
    if not text.strip():
        return []
    [vec] = embedder.embed_batch([text])
    raw = store.query_episodic(embedding=vec, top_k=top_k)
    return _build_citations(raw, memory_type=MemoryRecordType.EPISODIC.value)


def query_semantic(
    text: str,
    *,
    top_k: int = 5,
    subject: str | None = None,
    embedder: Embedder,
    store: CampaignMemoryStore,
) -> list[MemoryCitation]:
    """Retrieve the top-k most similar semantic facts for `text`.

    Optional `subject` filter narrows to facts about a specific noun
    phrase (substring-exact match on metadata). Superseded facts
    (those with non-empty `superseded_by_id`) are filtered out at
    query time — callers never see obsolete canon.
    """
    if not text.strip():
        return []
    [vec] = embedder.embed_batch([text])
    where = {"subject": subject} if subject is not None else None
    raw = store.query_semantic(embedding=vec, top_k=top_k, where=where)
    citations = _build_citations(raw, memory_type=MemoryRecordType.SEMANTIC.value)
    # Filter superseded facts — they remain in Chroma for audit but must
    # not reach the DM or validator.
    return [c for c in citations if _not_superseded(raw, c)]


def query_npc(
    text: str,
    npc_id: str,
    *,
    top_k: int = 5,
    embedder: Embedder,
    store: CampaignMemoryStore,
) -> list[MemoryCitation]:
    """Retrieve the top-k most similar memories for `npc_id` matching `text`.

    `npc_id` is required — querying "all NPCs" is not a supported op.
    If `npc_id` is empty string or whitespace, returns [].
    """
    if not text.strip() or not npc_id.strip():
        return []
    [vec] = embedder.embed_batch([text])
    where = {"npc_id": npc_id}
    raw = store.query_npc(embedding=vec, top_k=top_k, where=where)
    return _build_citations(raw, memory_type=MemoryRecordType.NPC.value)


# --- internals ---------------------------------------------------------


def _build_citations(raw: dict[str, Any], *, memory_type: str) -> list[MemoryCitation]:
    """Unpack one Chroma query result dict into sorted `MemoryCitation`s.

    Chroma returns nested lists keyed by query index; we query one vector
    at a time so we index `[0]` throughout. Missing metadata fields map
    to None via the `_maybe_int` / `_maybe_str` sentinels (-1 and "").
    """
    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    citations: list[MemoryCitation] = []
    for _id, doc, meta, dist in zip(ids, docs, metas, dists, strict=True):
        citations.append(
            MemoryCitation(
                text=str(doc),
                memory_type=memory_type,
                scene_id=_maybe_int(meta.get("scene_id")),
                turn_id_first=_maybe_int(meta.get("turn_id_first")),
                turn_id_last=_maybe_int(meta.get("turn_id_last")),
                subject=_maybe_str(meta.get("subject")),
                created_at_iso=str(meta.get("created_at_iso", "")),
                score=1.0 - float(dist),
            )
        )
    citations.sort(key=lambda c: c.score, reverse=True)
    return citations


def _maybe_int(v: Any) -> int | None:
    """Map the `-1` sentinel (and missing) to None; otherwise coerce to int."""
    if v is None:
        return None
    iv = int(v)
    return None if iv == -1 else iv


def _maybe_str(v: Any) -> str | None:
    """Map empty string and missing to None; otherwise str()."""
    if v is None:
        return None
    sv = str(v)
    return None if sv == "" else sv


def _not_superseded(raw: dict[str, Any], citation: MemoryCitation) -> bool:
    """True if the citation's corresponding raw-metadata has empty `superseded_by_id`.

    The zip over raw metadatas and the built citation list is parallel —
    we find the citation's index by matching its `text` + `created_at_iso`
    (a pair that is effectively unique per campaign; collisions are
    acceptable since two identical facts would both be filtered the same
    way).
    """
    metas = (raw.get("metadatas") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    for doc, meta in zip(docs, metas, strict=True):
        if (
            str(doc) == citation.text
            and str(meta.get("created_at_iso", "")) == citation.created_at_iso
        ):
            return str(meta.get("superseded_by_id", "")) == ""
    # Should never happen; if it does, fail open (include the citation).
    return True
