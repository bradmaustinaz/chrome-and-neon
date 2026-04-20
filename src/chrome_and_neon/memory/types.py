"""Shared types for the memory layer.

Pure data types — no IO, no LLM, no Chroma. These TypedDicts describe the
metadata dict shape that accompanies every Chroma vector upsert. They
mirror (but do not duplicate) the `state.models.MemoryRecord` schema so
that the Chroma side and the SQLite side can be kept in sync manually.

Design note: Chroma metadata values are restricted to scalar primitives
(str, int, float, bool). Lists/dicts must be serialized; here, no field
requires that — all metadata fields are flat by construction.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, TypedDict

__all__ = [
    "BaseMemoryMetadata",
    "EpisodicMetadata",
    "FactCategory",
    "MemoryRecordType",
    "NpcMetadata",
    "ObservationKind",
    "SemanticMetadata",
]


class MemoryRecordType(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    NPC = "npc"


FactCategory = Literal["npc", "location", "faction", "favor", "event", "item", "other"]
ObservationKind = Literal["about_pc", "about_world", "about_self"]


class BaseMemoryMetadata(TypedDict):
    """Fields every memory chunk carries in Chroma metadata."""

    memory_type: str  # MemoryRecordType value (str for Chroma)
    campaign_slug: str
    created_at_iso: str  # ISO-8601 UTC, lexically sortable
    embedding_model: str  # e.g. "mxbai-embed-large"


class EpisodicMetadata(BaseMemoryMetadata):
    session_id: int
    scene_id: int
    turn_id_first: int  # Chroma scalars can't be None; use -1 sentinel
    turn_id_last: int  # Chroma scalars can't be None; use -1 sentinel
    kind: Literal["scene_summary", "scene_beat"]


class SemanticMetadata(BaseMemoryMetadata):
    source_scene_id: int
    source_turn_id: int  # -1 sentinel if not tied to a single turn
    fact_category: FactCategory
    subject: str
    superseded_by_id: str  # empty string sentinel if not superseded


class NpcMetadata(BaseMemoryMetadata):
    npc_id: str
    scene_id: int
    observation_kind: ObservationKind
