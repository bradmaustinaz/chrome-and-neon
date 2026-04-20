"""Post-scene summarization -- the orchestrator's scene-end hook.

`maybe_summarize_scene` is called after every DM turn by `run_dm_turn`
(D13). It:
1. Sums tokens across unsummarized turns in the scene. If below threshold,
   returns None (no-op).
2. Fetches the unsummarized turns.
3. Queries semantic memory to seed the summarizer with candidate facts
   that might be superseded this scene.
4. Invokes the summarizer agent.
5. Translates the LLM's `supersedes_ids` (which contain handle strings
   the prompt showed it) back to real chroma_ids.
6. Writes the response via `memory.writer.apply_summarizer_response`.
7. Marks the summarized turns so they don't get re-summarized.

Protocol errors propagate -- the caller (run_dm_turn) does NOT retry the
summarizer, since failure here is a misconfig (wrong JSON shape, etc.),
not a transient validator-reject.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Engine

from chrome_and_neon.agents.summarizer import (
    SummarizerAgent,
    SummarizerRequest,
    TurnRecord,
)
from chrome_and_neon.memory import semantic as memory_semantic
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.memory.writer import (
    SemanticFactInput,
    WriteReport,
    apply_summarizer_response,
)
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.state.repo import (
    fetch_unsummarized_turns,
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
    handle_to_chroma_id = _build_handle_map(candidates)

    request = SummarizerRequest(
        scene_description=scene_description,
        session_ordinal_hint=None,
        turns=turn_records,
        existing_fact_candidates=candidates,
    )
    response = summarizer_agent.invoke(request)

    # Translate LLM handles -> real chroma_ids. The prompt showed the LLM
    # `[id=subject|YYYY-MM-DD]` style handles; real chroma_ids aren't in
    # MemoryCitation. We look up each handle in the map built above.
    # Unknown handles are silently dropped rather than raising -- the LLM
    # may have hallucinated a candidate we never gave it. In M6 the map
    # is intentionally empty (see `_build_handle_map`), so all supersedes_ids
    # are dropped; the TODO there tracks the M6-v2 fix.
    translated_facts: list[SemanticFactInput] = []
    for fact in response.semantic_facts:
        real_ids: list[str] = []
        for handle in fact.supersedes_ids:
            real_id = handle_to_chroma_id.get(handle)
            if real_id is None:
                continue
            real_ids.append(real_id)
        translated_facts.append(fact.model_copy(update={"supersedes_ids": real_ids}))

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
        npc_observations=response.npc_observations,
    )

    # Mark turns so the next threshold check won't re-include them. Runs
    # AFTER the writer succeeds -- on failure, the turns stay unsummarized
    # and a subsequent call will retry (idempotent on deterministic ids).
    mark_turns_summarized(engine, turn_ids=turn_ids)

    return report


def _build_handle_map(candidates: list[MemoryCitation]) -> dict[str, str]:
    """Build {prompt_handle -> chroma_id} for supersession id translation.

    PROBLEM: `MemoryCitation` (A7) doesn't carry `chroma_id` -- Chroma
    returned it in `ids` but `_build_citations` dropped the field. Without
    it, we can't translate the LLM-emitted handle strings in
    `supersedes_ids` back to real chroma_ids that
    `apply_summarizer_response` needs.

    The plan's non-goals explicitly list "No dedup / merge across similar
    semantic facts. Supersession is the only consolidation primitive." --
    i.e. losing the supersession signal is survivable for M6. So D12 ships
    with an empty handle map: every `supersedes_ids` the LLM emits is
    dropped. The underlying semantic facts still land in Chroma + SQLite
    correctly; a superseded-in-spirit row just isn't flagged in metadata.

    TODO (M6-v2): extend `MemoryCitation` with `chroma_id` (A7 change)
    so this function can return a useful map. Two shapes that would work:
    (a) add `chroma_id: str` to the dataclass, updating `_build_citations`
        to pass it through from Chroma's `ids` list;
    (b) add a sibling query function that returns
        `list[tuple[str, MemoryCitation]]` (chroma_id + citation) so the
        public API of MemoryCitation stays narrow.
    Option (a) is simpler but ripples through A7 tests; option (b) is a
    narrower change. Either way, plumb the real id through here and use
    `agents.summarizer._format_candidate_id` (or a real id substitution)
    to build the handles. See the `D12 PROTOCOL NOTE` inside
    `agents.summarizer.SummarizerAgent.build_messages` for the matching
    counterpart note.
    """
    _ = candidates  # intentionally unused for M6
    return {}
