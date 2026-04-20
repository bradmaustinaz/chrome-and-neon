"""Post-scene summarization -- the orchestrator's scene-end hook.

`maybe_summarize_scene` is called after every DM turn by `run_dm_turn`
(D13). It:
1. Sums tokens across unsummarized turns in the scene. If below threshold,
   returns None (no-op).
2. Fetches the unsummarized turns.
3. Queries semantic memory to seed the summarizer with candidate facts
   that might be superseded this scene.
4. Invokes the summarizer agent.
5. Validates the LLM's `supersedes_ids` against the candidate set it was
   actually shown (dropping hallucinated ids).
6. Writes the response via `memory.writer.apply_summarizer_response`.
7. Marks the summarized turns so they don't get re-summarized.

Protocol errors propagate -- the caller (run_dm_turn) does NOT retry the
summarizer, since failure here is a misconfig (wrong JSON shape, etc.),
not a transient validator-reject.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Engine

from chrome_and_neon.agents.dm import NpcSummary
from chrome_and_neon.agents.summarizer import (
    SummarizerAgent,
    SummarizerRequest,
    TurnRecord,
)
from chrome_and_neon.memory import semantic as memory_semantic
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.writer import (
    NpcObservationInput,
    SemanticFactInput,
    WriteReport,
    apply_summarizer_response,
)
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.state.repo import (
    fetch_unsummarized_turns,
    list_npcs,
    mark_turns_summarized,
    sum_unsummarized_scene_tokens,
)

__all__ = ["maybe_summarize_scene"]


def maybe_summarize_scene(
    *,
    engine: Engine,
    memory_store: CampaignMemoryStore,
    embedder: Embedder,
    summarizer_agent: SummarizerAgent,
    campaign_slug: str,
    session_id: int,
    scene_id: int,
    scene_description: str,
    threshold: int,
    candidate_top_k: int = 10,
) -> WriteReport | None:
    """Run one summarizer pass if the scene has enough unsummarized tokens.

    Returns None when below threshold (no-op). Returns a WriteReport on
    success. Raises on summarizer protocol errors.

    `candidate_top_k` controls how many prior semantic facts the summarizer
    sees as supersession candidates. Default 10 -- enough to cover the
    scene's obvious subjects without overflowing the prompt.

    Ordering note: the token-threshold check runs FIRST. Nothing is
    queried, no memory state is touched, if the scene is below threshold.
    Turn `summarized_at` stamping happens AFTER `apply_summarizer_response`
    returns successfully -- a writer failure means the next call will
    retry the same turns (the summarizer is deterministic enough for
    repeat invocations to upsert stably, and the episodic/semantic writes
    are idempotent on deterministic ids).
    """
    tokens = sum_unsummarized_scene_tokens(engine, scene_id)
    if tokens < threshold:
        return None

    turns = fetch_unsummarized_turns(engine, scene_id)
    if not turns:
        # Threshold met but no turns -- shouldn't happen, but guard against
        # it (e.g. a schema migration left summarized_at NULL for turns
        # that were never actually summarized, or the threshold got
        # reduced below a single turn's token count).
        return None

    turn_records = [
        TurnRecord(
            ordinal=t.ordinal,
            player_input=t.player_input,
            narration=t.narration,
            speaker_npc_slug=t.speaker_npc_slug,
        )
        for t in turns
    ]
    turn_ids = [t.id for t in turns if t.id is not None]
    turn_id_first = turn_ids[0]
    turn_id_last = turn_ids[-1]

    # Seed candidates -- query semantic memory using the scene description
    # as the "what's this scene about" proxy. The summarizer gets candidates
    # it might contradict; the LLM quotes the ones that are genuinely
    # superseded via `supersedes_ids`.
    candidates = memory_semantic.query(
        scene_description,
        top_k=candidate_top_k,
        embedder=embedder,
        store=memory_store,
    )
    # The summarizer prompt shows the LLM each candidate's real `chroma_id`
    # in brackets, and `supersedes_ids` is expected to quote those ids back
    # verbatim. We validate against the set of ids actually shown so a
    # hallucinated id can't corrupt the supersede chain.
    known_chroma_ids = {c.chroma_id for c in candidates}

    # M7 follow-up: hand the summarizer the campaign's real NPC slugs so it
    # doesn't invent slugs from display names. Same belt-and-braces defense
    # as supersedes_ids -- any npc_observation whose slug isn't in the
    # seeded set is dropped below.
    seeded_npc_rows = list_npcs(engine)
    seeded_slug_set = {n.slug for n in seeded_npc_rows}
    seeded_summaries = [
        NpcSummary(
            slug=n.slug,
            name=n.name,
            role=n.role,
            pronouns=n.pronouns,
            personality_notes=n.personality_notes,
        )
        for n in seeded_npc_rows
    ]

    request = SummarizerRequest(
        scene_description=scene_description,
        session_ordinal_hint=None,
        turns=turn_records,
        existing_fact_candidates=candidates,
        seeded_npcs=seeded_summaries,
    )
    response = summarizer_agent.invoke(request)

    # Validate each supersedes_id against the candidate set. Unknown ids are
    # silently dropped -- the LLM occasionally invents identifiers and we
    # do not want a hallucinated id to flag a real fact as superseded.
    translated_facts: list[SemanticFactInput] = []
    for fact in response.semantic_facts:
        real_ids = [cid for cid in fact.supersedes_ids if cid in known_chroma_ids]
        translated_facts.append(fact.model_copy(update={"supersedes_ids": real_ids}))

    # Drop npc_observations whose slug isn't in the seeded set. Same
    # hallucination-defense pattern as supersedes_ids above. When the
    # campaign has no seeded NPCs at all, pass through unchanged so
    # pre-M7 behavior is preserved.
    filtered_npc_obs: list[NpcObservationInput]
    if seeded_slug_set:
        filtered_npc_obs = [
            obs for obs in response.npc_observations if obs.npc_id in seeded_slug_set
        ]
    else:
        filtered_npc_obs = list(response.npc_observations)

    # Capture `now` once so every memory record written in this scene share
    # the same `created_at_iso` -- episodic, semantic, and npc rows all get
    # the same timestamp, which makes scene-level audit queries straightforward.
    now = datetime.now(UTC)

    # Apply the writes. This is where a late failure can happen; if it
    # raises, we deliberately do NOT mark the turns summarized below.
    report = apply_summarizer_response(
        engine=engine,
        store=memory_store,
        embedder=embedder,
        campaign_slug=campaign_slug,
        session_id=session_id,
        scene_id=scene_id,
        turn_id_first=turn_id_first,
        turn_id_last=turn_id_last,
        now=now,
        episodic_summary=response.episodic_summary,
        semantic_facts=translated_facts,
        npc_observations=filtered_npc_obs,
    )

    # Mark turns so the next threshold check won't re-include them. Runs
    # AFTER the writer succeeds -- on failure, the turns stay unsummarized
    # and a subsequent call will retry (idempotent on deterministic ids).
    mark_turns_summarized(engine, turn_ids=turn_ids)

    return report
