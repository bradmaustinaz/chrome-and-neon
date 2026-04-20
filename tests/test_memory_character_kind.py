"""Tests for observation_kind filter on memory/character queries (M7 B4+B5)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from chrome_and_neon.memory import character
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.repo import create_campaign

SLUG = "neon-dreams"
NAME = "Neon Dreams"


def _ts() -> datetime:
    return datetime(2026, 4, 20, 12, 0, 0, tzinfo=UTC)


def _seed_three_kinds(tmp_path: Path):
    create_campaign(tmp_path, name=NAME)
    engine = open_engine(tmp_path, SLUG)
    store = CampaignMemoryStore.open(tmp_path, SLUG)
    embedder = StubEmbedder(dim=16)
    character.write_observation(
        engine=engine,
        store=store,
        embedder=embedder,
        campaign_slug=SLUG,
        npc_id="maya",
        scene_id=1,
        observation_kind="about_pc",
        observation_text="Watson paid in eddies and didn't haggle.",
        created_at=_ts(),
    )
    character.write_observation(
        engine=engine,
        store=store,
        embedder=embedder,
        campaign_slug=SLUG,
        npc_id="maya",
        scene_id=1,
        observation_kind="about_world",
        observation_text="Watson's crew is picking jobs in Heywood.",
        created_at=_ts(),
    )
    character.write_observation(
        engine=engine,
        store=store,
        embedder=embedder,
        campaign_slug=SLUG,
        npc_id="maya",
        scene_id=1,
        observation_kind="about_self",
        observation_text="My cyberarm is acting up in wet weather.",
        created_at=_ts(),
    )
    return engine, store, embedder


def test_query_without_kind_returns_all(tmp_path: Path) -> None:
    engine, store, embedder = _seed_three_kinds(tmp_path)
    try:
        results = character.query(
            "the PC", "maya", top_k=10, embedder=embedder, store=store
        )
        assert len(results) == 3
    finally:
        engine.dispose()


def test_query_filters_by_observation_kind(tmp_path: Path) -> None:
    engine, store, embedder = _seed_three_kinds(tmp_path)
    try:
        about_pc = character.query(
            "the PC",
            "maya",
            top_k=10,
            embedder=embedder,
            store=store,
            observation_kind="about_pc",
        )
        assert len(about_pc) == 1
        assert "Watson paid in eddies" in about_pc[0].text

        about_world = character.query(
            "the PC",
            "maya",
            top_k=10,
            embedder=embedder,
            store=store,
            observation_kind="about_world",
        )
        assert len(about_world) == 1
        assert "Heywood" in about_world[0].text

        about_self = character.query(
            "the PC",
            "maya",
            top_k=10,
            embedder=embedder,
            store=store,
            observation_kind="about_self",
        )
        assert len(about_self) == 1
        assert "cyberarm" in about_self[0].text
    finally:
        engine.dispose()


def test_query_kind_with_no_matches_returns_empty(tmp_path: Path) -> None:
    """Filter on a kind that was not written — empty list, not all rows."""
    engine, store, embedder = _seed_three_kinds(tmp_path)
    try:
        # Write only about_pc observations for a different NPC
        results = character.query(
            "the PC",
            "unknown-npc",
            top_k=10,
            embedder=embedder,
            store=store,
            observation_kind="about_pc",
        )
        assert results == []
    finally:
        engine.dispose()
