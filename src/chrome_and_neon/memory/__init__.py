"""Memory layer — Chroma-backed episodic / semantic / per-NPC stores.

Phase A4+A5: pure types + deterministic id helper.
Phase A6: Chroma persistent-client wrapper.
Phase A7: MemoryCitation + per-collection query functions.
Phase A8 (this commit): per-store write/read facades — `episodic`,
`semantic`, `character`. Call as `memory.episodic.write_scene_summary(...)`
or `memory.semantic.query(...)` — the facade modules are not flattened
into the package namespace.
"""

from __future__ import annotations

from chrome_and_neon.memory import character, episodic, semantic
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
from chrome_and_neon.memory.writer import (
    NpcObservationInput,
    SemanticFactInput,
    WriteReport,
    apply_summarizer_response,
)

__all__ = [
    "BaseMemoryMetadata",
    "CampaignMemoryStore",
    "EpisodicMetadata",
    "FactCategory",
    "MemoryCitation",
    "MemoryRecordType",
    "NpcMetadata",
    "NpcObservationInput",
    "ObservationKind",
    "SemanticFactInput",
    "SemanticMetadata",
    "WriteReport",
    "apply_summarizer_response",
    "character",
    "episodic",
    "make_memory_id",
    "query_episodic",
    "query_npc",
    "query_semantic",
    "semantic",
]
