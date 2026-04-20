"""Deterministic memory-record ID generation.

Ids are sha256(campaign_slug|memory_type|seed_parts...)[:16]. Deterministic
so tests can assert exact ids; prefix-truncated to 16 hex chars to keep
metadata small. The `rag.ingest._chunk_id` helper is the precedent.

Memory_type is part of the seed so that the same logical seed across
different memory types yields different ids (avoids collision between,
say, an episodic record tagged to (scene=5, turn=10) and a semantic
fact tagged to the same scene/turn).
"""

from __future__ import annotations

import hashlib

from chrome_and_neon.memory.types import MemoryRecordType

__all__ = ["make_memory_id"]


def make_memory_id(
    *,
    campaign_slug: str,
    memory_type: MemoryRecordType,
    seed_parts: list[str],
) -> str:
    """Build a deterministic 16-hex-char id for a memory record.

    The id is `sha256(campaign_slug|memory_type|seed_parts_joined)[:16]`.
    `seed_parts` is caller-supplied — it should contain enough distinguishing
    fields that two different logical records produce different ids within
    the same (campaign_slug, memory_type) scope. Examples:
    - Episodic scene_summary: ["scene", str(scene_id)].
    - Semantic fact: ["fact", subject, fact_text_hash_prefix].
    - Npc observation: ["npc", npc_id, str(scene_id), observation_text_hash_prefix].

    The caller owns choosing seeds stable enough for their dedup needs.
    """
    parts = [campaign_slug, memory_type.value, *seed_parts]
    key = "|".join(parts).encode("utf-8")
    return hashlib.sha256(key).hexdigest()[:16]
