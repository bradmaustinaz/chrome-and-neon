"""Memory layer — Chroma-backed episodic / semantic / per-NPC stores.

Phase A4+A5 (this commit): pure types + deterministic id helper.
More facets land in A6-A9.
"""

from __future__ import annotations

from chrome_and_neon.memory.ids import make_memory_id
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
    "EpisodicMetadata",
    "FactCategory",
    "MemoryRecordType",
    "NpcMetadata",
    "ObservationKind",
    "SemanticMetadata",
    "make_memory_id",
]
