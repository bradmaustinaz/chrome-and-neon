"""Memory layer — Chroma-backed episodic / semantic / per-NPC stores.

Phase A4+A5: pure types + deterministic id helper.
Phase A6: Chroma persistent-client wrapper.
Phase A7 (this commit): MemoryCitation + per-collection query functions.
More facets land in A8-A9.
"""

from __future__ import annotations

from chrome_and_neon.memory.ids import make_memory_id
from chrome_and_neon.memory.query import (
    MemoryCitation,
    query_episodic,
    query_npc,
    query_semantic,
)
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.types import (
    BaseMemoryMetadata,
    EpisodicMetadata,
    FactCategory,
    MemoryRecordType,
    NpcMetadata,
    ObservationKind,
    SemanticMetadata,
)

__all__ = [
    "BaseMemoryMetadata",
    "CampaignMemoryStore",
    "EpisodicMetadata",
    "FactCategory",
    "MemoryCitation",
    "MemoryRecordType",
    "NpcMetadata",
    "ObservationKind",
    "SemanticMetadata",
    "make_memory_id",
    "query_episodic",
    "query_npc",
    "query_semantic",
]
