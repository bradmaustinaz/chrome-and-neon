"""Tests for the pure-data memory types."""

from __future__ import annotations

from chrome_and_neon.memory.types import (
    EpisodicMetadata,
    MemoryRecordType,
    NpcMetadata,
    SemanticMetadata,
)


def test_memory_record_type_values() -> None:
    assert MemoryRecordType.EPISODIC.value == "episodic"
    assert MemoryRecordType.SEMANTIC.value == "semantic"
    assert MemoryRecordType.NPC.value == "npc"


def test_memory_record_type_is_str_subclass() -> None:
    # StrEnum members are also real str instances — lock that contract in.
    assert isinstance(MemoryRecordType.EPISODIC, str)
    assert isinstance(MemoryRecordType.SEMANTIC, str)
    assert isinstance(MemoryRecordType.NPC, str)


def test_episodic_metadata_construction() -> None:
    meta: EpisodicMetadata = {
        "memory_type": MemoryRecordType.EPISODIC.value,
        "campaign_slug": "night-city-blues",
        "created_at_iso": "2026-04-19T12:00:00Z",
        "embedding_model": "mxbai-embed-large",
        "session_id": 1,
        "scene_id": 4,
        "turn_id_first": 10,
        "turn_id_last": 18,
        "kind": "scene_summary",
    }
    assert meta["memory_type"] == "episodic"
    assert meta["session_id"] == 1
    assert meta["scene_id"] == 4
    assert meta["turn_id_first"] == 10
    assert meta["turn_id_last"] == 18
    assert meta["kind"] == "scene_summary"


def test_episodic_metadata_sentinel_turn_ids() -> None:
    # -1 sentinel is legal for turn_id_first / turn_id_last.
    meta: EpisodicMetadata = {
        "memory_type": MemoryRecordType.EPISODIC.value,
        "campaign_slug": "slug",
        "created_at_iso": "2026-04-19T12:00:00Z",
        "embedding_model": "mxbai-embed-large",
        "session_id": 1,
        "scene_id": 1,
        "turn_id_first": -1,
        "turn_id_last": -1,
        "kind": "scene_beat",
    }
    assert meta["turn_id_first"] == -1
    assert meta["turn_id_last"] == -1


def test_semantic_metadata_construction() -> None:
    meta: SemanticMetadata = {
        "memory_type": MemoryRecordType.SEMANTIC.value,
        "campaign_slug": "night-city-blues",
        "created_at_iso": "2026-04-19T12:00:00Z",
        "embedding_model": "mxbai-embed-large",
        "source_scene_id": 3,
        "source_turn_id": 11,
        "fact_category": "npc",
        "subject": "Dexter DeShawn",
        "superseded_by_id": "",
    }
    assert meta["memory_type"] == "semantic"
    assert meta["fact_category"] == "npc"
    assert meta["subject"] == "Dexter DeShawn"
    assert meta["superseded_by_id"] == ""


def test_semantic_metadata_sentinel_values() -> None:
    # -1 for int, "" for str — document the sentinel contract.
    meta: SemanticMetadata = {
        "memory_type": MemoryRecordType.SEMANTIC.value,
        "campaign_slug": "slug",
        "created_at_iso": "2026-04-19T12:00:00Z",
        "embedding_model": "mxbai-embed-large",
        "source_scene_id": 1,
        "source_turn_id": -1,
        "fact_category": "event",
        "subject": "market-crash",
        "superseded_by_id": "",
    }
    assert meta["source_turn_id"] == -1
    assert meta["superseded_by_id"] == ""


def test_npc_metadata_construction() -> None:
    meta: NpcMetadata = {
        "memory_type": MemoryRecordType.NPC.value,
        "campaign_slug": "night-city-blues",
        "created_at_iso": "2026-04-19T12:00:00Z",
        "embedding_model": "mxbai-embed-large",
        "npc_id": "dexter-deshawn",
        "scene_id": 3,
        "observation_kind": "about_pc",
    }
    assert meta["memory_type"] == "npc"
    assert meta["npc_id"] == "dexter-deshawn"
    assert meta["scene_id"] == 3
    assert meta["observation_kind"] == "about_pc"


def test_fact_category_literal_values() -> None:
    # Runtime smoke test: every FactCategory value can populate the field.
    # (Type-checker enforces it at authoring time; this is a regression guard.)
    categories = ["npc", "location", "faction", "favor", "event", "item", "other"]
    for cat in categories:
        meta: SemanticMetadata = {
            "memory_type": MemoryRecordType.SEMANTIC.value,
            "campaign_slug": "slug",
            "created_at_iso": "2026-04-19T12:00:00Z",
            "embedding_model": "mxbai-embed-large",
            "source_scene_id": 1,
            "source_turn_id": 1,
            "fact_category": cat,  # type: ignore[typeddict-item]
            "subject": "x",
            "superseded_by_id": "",
        }
        assert meta["fact_category"] == cat


def test_observation_kind_literal_values() -> None:
    for kind in ("about_pc", "about_world", "about_self"):
        meta: NpcMetadata = {
            "memory_type": MemoryRecordType.NPC.value,
            "campaign_slug": "slug",
            "created_at_iso": "2026-04-19T12:00:00Z",
            "embedding_model": "mxbai-embed-large",
            "npc_id": "npc-1",
            "scene_id": 1,
            "observation_kind": kind,  # type: ignore[typeddict-item]
        }
        assert meta["observation_kind"] == kind
