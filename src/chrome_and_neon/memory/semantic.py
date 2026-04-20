"""Facade for the semantic memory store — canonical campaign facts.

Semantic facts are the "established canon" — the validator treats them
as ground truth that the DM must not contradict. Written by the
summarizer agent (never by NPCs). Superseded via `supersede_fact(...)`
when a newer fact replaces an earlier one; superseded records remain
in Chroma for audit but are filtered out at query time (A7 handles the
filter).
"""

from __future__ import annotations

import hashlib
from datetime import datetime

from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError

from chrome_and_neon.memory._util import embedder_model_name, is_chroma_id_unique_violation
from chrome_and_neon.memory.ids import make_memory_id
from chrome_and_neon.memory.query import MemoryCitation, query_semantic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.types import FactCategory, MemoryRecordType
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.state.repo import (
    record_memory_record,
    update_memory_record_superseded,
)

__all__ = ["query", "query_by_subjects", "supersede_fact", "write_fact"]


def write_fact(
    *,
    engine: Engine,
    store: CampaignMemoryStore,
    embedder: Embedder,
    campaign_slug: str,
    source_scene_id: int | None,
    source_turn_id: int | None,
    subject: str,
    fact_category: FactCategory,
    fact_text: str,
    created_at: datetime,
) -> str:
    """Write one semantic fact. SQLite mirror first, then Chroma.

    Returns the deterministic `chroma_id`. Deterministic so re-emitting
    the same fact (same subject + same text) is a no-op via Chroma's
    upsert-on-same-id semantics. If the SQLite mirror already has the
    row (e.g. replay after a prior Chroma failure), we swallow
    `IntegrityError` and refresh the Chroma vector.

    `source_scene_id` is optional: summarizer-emitted facts carry the
    originating scene id, but dossier-extracted facts (M7.5) have no
    source scene -- they predate any play. `None` is stored as the -1
    sentinel in Chroma metadata to match the rest of this file's
    int-in-metadata convention; readers map -1 back to None.
    """
    # Hash the fact_text so two facts about the same subject but with
    # different wording get different ids (avoids collisions when the
    # summarizer rewrites an existing fact rather than superseding it).
    text_hash = hashlib.sha256(fact_text.encode("utf-8")).hexdigest()[:12]
    chroma_id = make_memory_id(
        campaign_slug=campaign_slug,
        memory_type=MemoryRecordType.SEMANTIC,
        seed_parts=["fact", subject, text_hash],
    )
    # `IntegrityError` catch handles the replay case — see the matching
    # comment in `episodic.write_scene_summary`. Narrow to the chroma_id
    # UNIQUE violation only.
    try:
        record_memory_record(
            engine,
            chroma_id=chroma_id,
            memory_type=MemoryRecordType.SEMANTIC.value,
            campaign_slug=campaign_slug,
            session_id=None,
            scene_id=source_scene_id,
            turn_id_first=None,
            turn_id_last=None,
            subject=subject,
            fact_category=fact_category,
            observation_kind=None,
            npc_id=None,
            text=fact_text,
            embedding_model=embedder_model_name(embedder),
        )
    except IntegrityError as exc:
        if not is_chroma_id_unique_violation(exc):
            raise
    [vec] = embedder.embed_batch([fact_text])
    meta: dict[str, object] = {
        "memory_type": MemoryRecordType.SEMANTIC.value,
        "campaign_slug": campaign_slug,
        "created_at_iso": created_at.isoformat(),
        "embedding_model": embedder_model_name(embedder),
        "source_scene_id": source_scene_id if source_scene_id is not None else -1,
        "source_turn_id": source_turn_id if source_turn_id is not None else -1,
        "fact_category": fact_category,
        "subject": subject,
        "superseded_by_id": "",
    }
    store.upsert_semantic(
        ids=[chroma_id],
        embeddings=[vec],
        documents=[fact_text],
        metadatas=[meta],
    )
    return chroma_id


def supersede_fact(
    *,
    engine: Engine,
    store: CampaignMemoryStore,
    old_chroma_id: str,
    new_chroma_id: str,
) -> None:
    """Mark `old_chroma_id` as superseded by `new_chroma_id`.

    Updates both the SQLite mirror (via `update_memory_record_superseded`,
    which raises `ValueError` if the id doesn't exist) and the Chroma
    metadata for the superseded row. The Chroma embedding and document
    are preserved by read-modify-writing them through `upsert_semantic`.

    Reaches into `store._semantic` directly. Deliberate — adding a public
    `get_record` / `update_record` to `CampaignMemoryStore` (A6) would
    expand the store's surface area beyond M6's minimum, and we only
    need this once (here). If A9's writer needs it too, promote to a
    public method then.

    Repeat calls with the same `(old_chroma_id, new_chroma_id)` pair are
    idempotent — SQLite just re-writes the same value, Chroma just
    re-upserts the same metadata. Repeat calls with a DIFFERENT
    `new_chroma_id` intentionally overwrite the prior supersede pointer
    (chain replacement). Chain-walking back to the original is not
    implemented in M6 (see plan non-goals).
    """
    # SQLite mirror first — if it's missing, raise cleanly before we
    # touch Chroma. Matches the fail-forward ordering used elsewhere.
    update_memory_record_superseded(engine, chroma_id=old_chroma_id, superseded_by_id=new_chroma_id)
    raw = store._semantic.get(
        ids=[old_chroma_id],
        include=["embeddings", "documents", "metadatas"],
    )
    # Chroma's get() can return numpy arrays for embeddings, so we can't
    # short-circuit with `raw.get("embeddings") or [[]]` — numpy truthiness
    # on a multi-element array raises. Check ids explicitly instead.
    raw_ids = raw.get("ids") or []
    if len(raw_ids) == 0:
        # SQLite mirror has the row but Chroma doesn't — inconsistent
        # state, but the SQLite side is already updated. Return rather
        # than fabricating a vector; a later rebuild from the mirror
        # can correct this.
        return
    metas = raw.get("metadatas") or [{}]
    docs = raw.get("documents") or [""]
    embs = raw.get("embeddings")
    if embs is None or len(embs) == 0:
        return
    old_meta = dict(metas[0] or {})
    old_meta["superseded_by_id"] = new_chroma_id
    store.upsert_semantic(
        ids=[old_chroma_id],
        embeddings=[list(embs[0])],
        documents=[docs[0]],
        metadatas=[old_meta],
    )


def query(
    text: str,
    *,
    top_k: int = 5,
    subject: str | None = None,
    embedder: Embedder,
    store: CampaignMemoryStore,
) -> list[MemoryCitation]:
    """Semantic fact search — superseded facts filtered out."""
    return query_semantic(text, top_k=top_k, subject=subject, embedder=embedder, store=store)


def query_by_subjects(
    subjects: list[str],
    *,
    store: CampaignMemoryStore,
) -> list[MemoryCitation]:
    """Metadata-only fetch: all non-superseded semantic facts whose `subject`
    is in `subjects`.

    Unlike `query(text, subject=...)` which does vector similarity over the
    text, this is a deterministic metadata filter via Chroma's `get()`. It's
    the right primitive for "route all facts about these named entities into
    canon_context" — e.g. every DM turn pulls the dossier facts for every
    seeded NPC so the DM can't invent details that contradict canon.

    Empty-input fast path: empty list returns empty list (no Chroma roundtrip).
    """
    if not subjects:
        return []
    # Chroma requires $in for a multi-value metadata match.
    where: dict[str, object] = (
        {"subject": subjects[0]} if len(subjects) == 1 else {"subject": {"$in": list(subjects)}}
    )
    raw = store._semantic.get(
        where=where,
        include=["documents", "metadatas"],
    )
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    citations: list[MemoryCitation] = []
    for _id, doc, meta in zip(ids, docs, metas, strict=True):
        meta = meta or {}
        if str(meta.get("superseded_by_id", "")) != "":
            continue
        subject_val = meta.get("subject")
        citations.append(
            MemoryCitation(
                text=str(doc),
                memory_type=MemoryRecordType.SEMANTIC.value,
                chroma_id=str(_id),
                scene_id=_maybe_scene_id(meta.get("source_scene_id")),
                turn_id_first=None,
                turn_id_last=None,
                subject=str(subject_val) if subject_val else None,
                created_at_iso=str(meta.get("created_at_iso", "")),
                score=1.0,  # exact metadata match, not a similarity score
            )
        )
    return citations


def _maybe_scene_id(v: object) -> int | None:
    """Map the -1 sentinel (or missing) to None; else coerce to int."""
    if v is None:
        return None
    if isinstance(v, int):
        return None if v == -1 else v
    if isinstance(v, str):
        try:
            iv = int(v)
        except ValueError:
            return None
        return None if iv == -1 else iv
    return None
