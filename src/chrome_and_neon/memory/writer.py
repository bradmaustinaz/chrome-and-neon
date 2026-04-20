"""Single orchestrator-facing entry point for writing summarizer output.

`apply_summarizer_response` composes episodic + semantic + npc writes into
one call, wrapping the three facade modules (`memory.episodic`,
`memory.semantic`, `memory.character`). Returns a `WriteReport` with
counts per memory type.

Input DTOs (`SemanticFactInput`, `NpcObservationInput`) live here
deliberately — `memory/` cannot import from `agents/`, so these types
are defined at the consumer (memory/) and B10's summarizer imports them
from here when building its `SummarizerResponse`.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field
from sqlalchemy import Engine

from chrome_and_neon.memory import character, episodic, semantic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.types import FactCategory, ObservationKind
from chrome_and_neon.rag.embedder import Embedder

__all__ = [
    "NpcObservationInput",
    "SemanticFactInput",
    "WriteReport",
    "apply_summarizer_response",
]


class SemanticFactInput(BaseModel):
    """One semantic fact emitted by the summarizer.

    `supersedes_ids` lists prior `chroma_id`s this fact replaces. Each
    id is validated to exist at write time via `state.repo` (raises
    ValueError on miss) — the summarizer is expected to quote real ids
    it was fed in its `existing_fact_candidates` prompt section.
    """

    fact_text: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    fact_category: FactCategory
    supersedes_ids: list[str] = Field(default_factory=list)


class NpcObservationInput(BaseModel):
    """One per-NPC observation emitted by the summarizer."""

    npc_id: str = Field(min_length=1, pattern=r"^[a-z0-9-]+$")
    observation_text: str = Field(min_length=1)
    observation_kind: ObservationKind


class WriteReport(BaseModel):
    """Count of rows written per memory type.

    `superseded` counts the number of prior semantic facts marked
    superseded as a side effect of new fact writes. Supersession is NOT
    double-counted against `semantic_written` — the two are independent.
    """

    episodic_written: int = 0
    semantic_written: int = 0
    npc_written: int = 0
    superseded: int = 0


def apply_summarizer_response(
    *,
    engine: Engine,
    store: CampaignMemoryStore,
    embedder: Embedder,
    campaign_slug: str,
    session_id: int,
    scene_id: int,
    turn_id_first: int,
    turn_id_last: int,
    now: datetime,
    episodic_summary: str,
    semantic_facts: list[SemanticFactInput],
    npc_observations: list[NpcObservationInput],
) -> WriteReport:
    """Write one scene's memory in one call.

    Ordering:
    1. Episodic summary (always exactly one — the scene-summary record).
    2. Semantic facts (zero or more), each followed by its supersessions.
    3. NPC observations (zero or more).

    Episodic is written first so that if any step fails partway through,
    at least the scene summary exists. Semantic supersession runs AFTER
    the new fact is written, so the supersede chain points `old -> new`
    where `new.chroma_id` is already in Chroma.

    Every write goes through the corresponding facade module; no raw
    store or repo calls here.
    """
    report = WriteReport()

    # 1. Episodic scene summary.
    episodic.write_scene_summary(
        engine=engine,
        store=store,
        embedder=embedder,
        campaign_slug=campaign_slug,
        session_id=session_id,
        scene_id=scene_id,
        turn_id_first=turn_id_first,
        turn_id_last=turn_id_last,
        summary_text=episodic_summary,
        created_at=now,
    )
    report.episodic_written = 1

    # 2. Semantic facts + their supersessions.
    for fact in semantic_facts:
        new_id = semantic.write_fact(
            engine=engine,
            store=store,
            embedder=embedder,
            campaign_slug=campaign_slug,
            source_scene_id=scene_id,
            source_turn_id=None,
            subject=fact.subject,
            fact_category=fact.fact_category,
            fact_text=fact.fact_text,
            created_at=now,
        )
        report.semantic_written += 1
        for old_id in fact.supersedes_ids:
            semantic.supersede_fact(
                engine=engine,
                store=store,
                old_chroma_id=old_id,
                new_chroma_id=new_id,
            )
            report.superseded += 1

    # 3. NPC observations.
    for obs in npc_observations:
        character.write_observation(
            engine=engine,
            store=store,
            embedder=embedder,
            campaign_slug=campaign_slug,
            npc_id=obs.npc_id,
            scene_id=scene_id,
            observation_kind=obs.observation_kind,
            observation_text=obs.observation_text,
            created_at=now,
        )
        report.npc_written += 1

    return report
