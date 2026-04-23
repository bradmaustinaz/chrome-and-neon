"""Facade for the per-NPC character memory store.

One observation = one thing a specific NPC noticed about the PC (or the
world, or itself). Written by the summarizer in M6 — live NPC agents
arrive in M7 and will also write here. No NPC table exists in state yet;
`npc_id` is a free-form string that M7 will bind to a real NPC row.
"""

from __future__ import annotations

import hashlib
from datetime import datetime

from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError

from chrome_and_neon.memory._util import embedder_model_name, is_chroma_id_unique_violation
from chrome_and_neon.memory.ids import make_memory_id
from chrome_and_neon.memory.query import MemoryCitation, query_npc
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.types import MemoryRecordType, ObservationKind
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.state.repo import record_memory_record

__all__ = ["query", "write_observation"]


def write_observation(
    *,
    engine: Engine,
    store: CampaignMemoryStore,
    embedder: Embedder,
    campaign_slug: str,
    npc_id: str,
    scene_id: int,
    observation_kind: ObservationKind,
    observation_text: str,
    created_at: datetime,
) -> str:
    """Write one NPC character observation. SQLite mirror first, then Chroma.

    `npc_id` is duplicated into the SQLite mirror's `subject` column so
    that later cross-collection searches ("what does anyone have to say
    about `maya-chen`?") can filter on `subject` without having to union
    across `npc_id` and `subject`. Chroma-side, `subject` is not written
    to the `npc_memory` metadata (NpcMetadata doesn't carry one).
    """
    text_hash = hashlib.sha256(observation_text.encode("utf-8")).hexdigest()[:12]
    chroma_id = make_memory_id(
        campaign_slug=campaign_slug,
        memory_type=MemoryRecordType.NPC,
        seed_parts=["obs", npc_id, str(scene_id), text_hash],
    )
    # `IntegrityError` catch handles the replay case — see the matching
    # comment in `episodic.write_scene_summary`. Narrow to the chroma_id
    # UNIQUE violation only.
    try:
        record_memory_record(
            engine,
            chroma_id=chroma_id,
            memory_type=MemoryRecordType.NPC.value,
            campaign_slug=campaign_slug,
            session_id=None,
            scene_id=scene_id,
            turn_id_first=None,
            turn_id_last=None,
            subject=npc_id,  # duplicate npc_id into subject for cross-collection searches
            fact_category=None,
            observation_kind=observation_kind,
            npc_id=npc_id,
            text=observation_text,
            embedding_model=embedder_model_name(embedder),
        )
    except IntegrityError as exc:
        if not is_chroma_id_unique_violation(exc):
            raise
    [vec] = embedder.embed_batch([observation_text])
    meta: dict[str, object] = {
        "memory_type": MemoryRecordType.NPC.value,
        "campaign_slug": campaign_slug,
        "created_at_iso": created_at.isoformat(),
        "embedding_model": embedder_model_name(embedder),
        "npc_id": npc_id,
        "scene_id": scene_id,
        "observation_kind": observation_kind,
    }
    store.upsert_npc(
        ids=[chroma_id],
        embeddings=[vec],
        documents=[observation_text],
        metadatas=[meta],
    )
    return chroma_id


def query(
    text: str,
    npc_id: str,
    *,
    top_k: int = 5,
    embedder: Embedder,
    store: CampaignMemoryStore,
    observation_kind: str | None = None,
) -> list[MemoryCitation]:
    """NPC observation search — filtered by npc_id, optionally by kind.

    `observation_kind` (M7 B5): passes through to `query_npc`. None = return all
    three kinds ("about_pc" / "about_world" / "about_self"). A specific kind
    narrows the result set to just that class of observation.
    """
    return query_npc(
        text,
        npc_id,
        top_k=top_k,
        embedder=embedder,
        store=store,
        observation_kind=observation_kind,
    )
