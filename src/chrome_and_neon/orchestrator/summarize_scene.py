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

import time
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
from chrome_and_neon.tracing import (
    TraceWriter,
    null_trace_writer,
)
from chrome_and_neon.tracing import (
    memory_citation_payload as _cit,
)

# Red-flag phrases that signal a semantic_fact is actually a scene-local
# ephemeral observation, not enduring canon. Surfaced by iter4 C05/E03:
# the summarizer wrote "Zara was using a safehouse in Heywood at the time
# of this meeting" as a canonical semantic_fact; the validator then
# correctly rejected future Zara scenes for being elsewhere. Prompt-level
# guidance is in SUMMARIZER_SYSTEM_PROMPT; this is belt-and-braces.
_EPHEMERAL_FACT_PHRASES: tuple[str, ...] = (
    "at the time of this meeting",
    "during this meeting",
    "during this scene",
    "at the time of this scene",
    "at this point in",
    "at this moment",
    "this moment,",
    "in this encounter",
    "in this scene",
    "currently at",
    "currently in",
    "this evening,",
    "just now,",
    "this session",
    "this turn",
)


def _is_ephemeral_fact(fact_text: str) -> str | None:
    """Return the matched red-flag phrase if `fact_text` looks scene-local,
    or None if it reads as enduring canon. Case-insensitive match.
    """
    lowered = fact_text.lower()
    for phrase in _EPHEMERAL_FACT_PHRASES:
        if phrase in lowered:
            return phrase
    return None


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
    trace: TraceWriter | None = None,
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
    t: TraceWriter = trace if trace is not None else null_trace_writer()

    tokens = sum_unsummarized_scene_tokens(engine, scene_id)
    if tokens < threshold:
        t.summarizer_threshold_check(
            unsummarized_token_sum=tokens,
            threshold=threshold,
            triggered=False,
        )
        return None

    turns = fetch_unsummarized_turns(engine, scene_id)
    if not turns:
        # Threshold met but no turns -- shouldn't happen, but guard against
        # it (e.g. a schema migration left summarized_at NULL for turns
        # that were never actually summarized, or the threshold got
        # reduced below a single turn's token count).
        t.summarizer_threshold_check(
            unsummarized_token_sum=tokens,
            threshold=threshold,
            triggered=False,
        )
        return None

    t.summarizer_threshold_check(
        unsummarized_token_sum=tokens,
        threshold=threshold,
        triggered=True,
    )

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
    t.memory_query(
        source="summarizer_candidates",
        memory_type="semantic",
        query_text=scene_description,
        top_k=candidate_top_k,
    )
    cand_start = time.monotonic()
    candidates = memory_semantic.query(
        scene_description,
        top_k=candidate_top_k,
        embedder=embedder,
        store=memory_store,
    )
    t.memory_query_result(
        results=[_cit(c) for c in candidates],
        latency_ms=int((time.monotonic() - cand_start) * 1000),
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

    # M7.5 N brute-force fix: augment candidates with dossier facts about the
    # seeded NPCs (subject-exact fetch, not similarity). Surfaced by C07 in
    # the matrix run -- the summarizer invented a new "Rex took the cyberarm
    # from an Arasaka corpse as a trophy" fact that contradicted his Militech
    # dossier, because vector similarity didn't surface dossier facts when the
    # scene text didn't mention cyberware. Feeding them as candidates lets
    # the summarizer supersede them (if truly outdated) rather than write
    # conflicting parallel facts.
    if seeded_npc_rows:
        subject_names = [n.name for n in seeded_npc_rows]
        t.memory_query(
            source="summarizer_dossier_candidates",
            memory_type="semantic",
            subjects=subject_names,
        )
        sub_start = time.monotonic()
        dossier_candidates = memory_semantic.query_by_subjects(subject_names, store=memory_store)
        t.memory_query_result(
            results=[_cit(c) for c in dossier_candidates],
            latency_ms=int((time.monotonic() - sub_start) * 1000),
        )
        # Dedupe against similarity hits already in `candidates`.
        existing_ids = {c.chroma_id for c in candidates}
        candidates = list(candidates) + [
            c for c in dossier_candidates if c.chroma_id not in existing_ids
        ]
        known_chroma_ids = known_chroma_ids | {c.chroma_id for c in dossier_candidates}

    request = SummarizerRequest(
        scene_description=scene_description,
        session_ordinal_hint=None,
        turns=turn_records,
        existing_fact_candidates=candidates,
        seeded_npcs=seeded_summaries,
    )
    # Summarizer LLM call -- route through invoke() since we don't need raw
    # text retention here (no orchestrator-level retry; a SummarizerProtocolError
    # propagates to the CLI). We still want the call traced. Build messages
    # manually so we can emit an llm_call event with the real prompt.
    sum_messages = summarizer_agent.build_messages(request)
    t.llm_call(
        role="summarizer",
        model=summarizer_agent.model,
        temperature=summarizer_agent.temperature,
        max_tokens=summarizer_agent.max_tokens,
        response_format=summarizer_agent.response_format,
        messages=[{"role": m.role, "content": m.content} for m in sum_messages],
    )
    sum_call_start = time.monotonic()
    response = summarizer_agent.invoke_with_messages(sum_messages, request)
    t.llm_response(
        role="summarizer",
        raw_content="(captured via invoke_with_messages)",
        latency_ms=int((time.monotonic() - sum_call_start) * 1000),
    )
    t.parse_result(
        role="summarizer",
        status="success",
        parsed=response.model_dump(mode="json"),
    )

    # Two-pass fact filtering:
    # 1. Drop any fact whose text contains an ephemeral red-flag phrase
    #    ("at the time of this meeting", "during this scene", etc.) -- those
    #    are scene-local observations that should live in episodic_summary,
    #    not as durable canon that constrains future scenes (iter4 C05/E03).
    # 2. Validate each remaining fact's supersedes_ids against the candidate
    #    set. Unknown ids are silently dropped -- the LLM occasionally
    #    invents identifiers and we do not want a hallucinated id to flag
    #    a real fact as superseded.
    #
    # The two passes have separate audit trails (`summarizer_dropped_ephemeral_facts`
    # and `dropped_supersedes_ids` in `summarizer_filter_results`). Reviewer
    # caught an earlier version that iterated `response.semantic_facts` in
    # pass 2, conflating ephemeral drops with id-hallucination drops.
    kept_facts: list[SemanticFactInput] = []
    dropped_ephemeral: list[dict[str, object]] = []
    for fact in response.semantic_facts:
        ephemeral_phrase = _is_ephemeral_fact(fact.fact_text)
        if ephemeral_phrase is not None:
            dropped_ephemeral.append(
                {
                    "fact_text": fact.fact_text[:200],
                    "subject": fact.subject,
                    "matched_phrase": ephemeral_phrase,
                }
            )
            continue
        kept_facts.append(fact)

    if dropped_ephemeral:
        t.event(
            "summarizer_dropped_ephemeral_facts",
            dropped=dropped_ephemeral,
        )

    translated_facts: list[SemanticFactInput] = []
    dropped_supersedes: list[dict[str, object]] = []
    for fact in kept_facts:
        real_ids = [cid for cid in fact.supersedes_ids if cid in known_chroma_ids]
        hallucinated = [cid for cid in fact.supersedes_ids if cid not in known_chroma_ids]
        if hallucinated:
            dropped_supersedes.append(
                {
                    "fact_text": fact.fact_text[:120],
                    "ids_dropped": hallucinated,
                    "reason": "unknown_chroma_id",
                }
            )
        translated_facts.append(fact.model_copy(update={"supersedes_ids": real_ids}))

    # Drop npc_observations whose slug isn't in the seeded set. Same
    # hallucination-defense pattern as supersedes_ids above. When the
    # campaign has no seeded NPCs at all, pass through unchanged so
    # pre-M7 behavior is preserved.
    filtered_npc_obs: list[NpcObservationInput]
    dropped_npc_obs: list[dict[str, object]] = []
    if seeded_slug_set:
        filtered_npc_obs = []
        for obs in response.npc_observations:
            if obs.npc_id in seeded_slug_set:
                filtered_npc_obs.append(obs)
            else:
                dropped_npc_obs.append(
                    {"obs": obs.model_dump(mode="json"), "reason": "unknown_slug"}
                )
    else:
        filtered_npc_obs = list(response.npc_observations)

    t.summarizer_filter_results(
        dropped_npc_observations=dropped_npc_obs,
        dropped_supersedes_ids=dropped_supersedes,
    )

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

    # WriteReport carries counts, not per-record lists. We emit counts in
    # the trace; the full content is already captured in the summarizer's
    # `parse_result` event (response.episodic_summary / .semantic_facts /
    # .npc_observations), so we don't lose any detail.
    t.summarizer_writes(
        episodic_written=[{"count": report.episodic_written}],
        semantic_written=[{"count": report.semantic_written, "superseded": report.superseded}],
        character_written=[{"count": report.npc_written}],
    )

    # Mark turns so the next threshold check won't re-include them. Runs
    # AFTER the writer succeeds -- on failure, the turns stay unsummarized
    # and a subsequent call will retry (idempotent on deterministic ids).
    mark_turns_summarized(engine, turn_ids=turn_ids)

    return report
