"""Memory layer — Chroma-backed episodic / semantic / per-NPC stores.

Phase A4+A5: pure types + deterministic id helper.
Phase A6 (this commit): Chroma persistent-client wrapper.
More facets land in A7-A9.
"""

from __future__ import annotations

from chrome_and_neon.memory.ids import make_memory_id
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
    "MemoryRecordType",
    "NpcMetadata",
    "ObservationKind",
    "SemanticMetadata",
    "make_memory_id",
]
