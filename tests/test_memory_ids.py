"""Tests for deterministic memory-id generation."""

from __future__ import annotations

from chrome_and_neon.memory.ids import make_memory_id
from chrome_and_neon.memory.types import MemoryRecordType


def test_deterministic_same_inputs_same_id() -> None:
    a = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    b = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    assert a == b


def test_different_seed_parts_different_id() -> None:
    a = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    b = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "6"],
    )
    assert a != b


def test_different_memory_type_different_id() -> None:
    # Same campaign_slug, same seed_parts, different type → different id.
    # This validates the "memory_type is part of the seed" rule.
    a = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    b = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.SEMANTIC,
        seed_parts=["scene", "5"],
    )
    c = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.NPC,
        seed_parts=["scene", "5"],
    )
    assert a != b
    assert a != c
    assert b != c


def test_different_campaign_slug_different_id() -> None:
    a = make_memory_id(
        campaign_slug="campaign-one",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    b = make_memory_id(
        campaign_slug="campaign-two",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    assert a != b


def test_id_is_16_hex_chars() -> None:
    out = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=["scene", "5"],
    )
    assert len(out) == 16
    assert all(c in "0123456789abcdef" for c in out)


def test_seed_parts_empty_list_still_produces_valid_id() -> None:
    # Edge case: empty seed_parts yields a valid 16-hex id, hash of
    # "slug|episodic|" (trailing separator from the join).
    out = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.EPISODIC,
        seed_parts=[],
    )
    assert len(out) == 16
    assert all(c in "0123456789abcdef" for c in out)


def test_seed_parts_preserves_order() -> None:
    a = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.SEMANTIC,
        seed_parts=["a", "b"],
    )
    b = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.SEMANTIC,
        seed_parts=["b", "a"],
    )
    assert a != b


def test_unicode_in_seed_parts_handled() -> None:
    # Japanese + emoji in seed_parts should not raise and should produce
    # a valid 16-hex id via utf-8 encoding.
    out = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.NPC,
        seed_parts=["主人公", "🔫", "ninja"],
    )
    assert len(out) == 16
    assert all(c in "0123456789abcdef" for c in out)


def test_unicode_distinct_from_ascii() -> None:
    # Sanity: unicode seed gives a different id than an ascii transliteration.
    a = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.NPC,
        seed_parts=["主人公"],
    )
    b = make_memory_id(
        campaign_slug="slug",
        memory_type=MemoryRecordType.NPC,
        seed_parts=["shujinkou"],
    )
    assert a != b
