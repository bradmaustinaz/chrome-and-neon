"""One DM narrate turn: DM -> RAG -> validator -> retry -> persist.

Only resident of `orchestrator/` in M5. Owns the rejection-retry loop,
the multi-turn history assembly for retries (Task 10), and the
ValidationAttempt persistence including orphaned rows on exhaustion
(Task 10).

Transient chat errors are handled one layer deeper (see
`openrouter.with_transient_retries`). By the time this function sees a
chat_fn exception, it's not transient — it should propagate.

M6/D13: threads per-campaign memory through the turn.
- `memory_query` retrieves (episodic, semantic) citations ONCE at the
  top of the turn (before the rejection-retry loop). The DM sees the
  combined list as `memory_context`; the validator sees only semantic
  as `canon_context` (semantic facts are campaign canon, episodic
  summaries are recent-context narrative — the validator must not
  reject against loose narrative recall).
- `summarizer_agent` + `memory_store` + `embedder` gate a post-pass
  call to `maybe_summarize_scene`. All three must be configured; if
  any is None the call is skipped (backward-compatible with M5).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, Field
from sqlalchemy import Engine

from chrome_and_neon.agents.base import AgentError, strip_json_fences
from chrome_and_neon.agents.dm import DMAgent, DMRequest, NpcSummary
from chrome_and_neon.agents.npc import NPCAgent
from chrome_and_neon.agents.summarizer import SummarizerAgent
from chrome_and_neon.agents.validator import (
    Fail,
    Pass,
    RejectionCategory,
    ValidatorAgent,
    ValidatorProtocolError,
    ValidatorRequest,
)
from chrome_and_neon.memory import semantic as memory_semantic
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.openrouter import ChatMessage
from chrome_and_neon.orchestrator.summarize_scene import maybe_summarize_scene
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.models import NPC
from chrome_and_neon.state.repo import (
    backfill_validation_attempt_turn_ids,
    get_npc_by_slug,
    list_npcs,
    record_turn,
    record_validation_attempt,
)
from chrome_and_neon.tracing import (
    TraceWriter,
    null_trace_writer,
)
from chrome_and_neon.tracing import (
    citation_payload as _rag_cit,
)
from chrome_and_neon.tracing import (
    memory_citation_payload as _cit,
)

if TYPE_CHECKING:
    from chrome_and_neon.orchestrator.run_npc_turn import NpcTurnResult

__all__ = [
    "DMTurnResult",
    "MemoryQueryFn",
    "NpcAgentFactory",
    "RAGQueryFn",
    "ValidatorExhaustedError",
    "run_dm_turn",
]


NpcAgentFactory = Callable[[NPC], NPCAgent]


class RAGQueryFn(Protocol):
    """A closure that retrieves `Citation`s for a given query text."""

    def __call__(
        self,
        text: str,
        *,
        chunk_types: list[str],
        top_k: int,
    ) -> list[Citation]: ...


class MemoryQueryFn(Protocol):
    """A closure that retrieves memory citations for a given query text.

    Returns (episodic_citations, semantic_citations) — two separate lists.
    DM receives both concatenated as `memory_context`; validator receives
    only `semantic` as `canon_context`. Semantic facts are treated as
    campaign canon; episodic summaries are recent-context narrative.

    `top_k` is per-list: the closure returns up to `top_k` episodic and
    up to `top_k` semantic citations (so up to `2 * top_k` records total
    flow into the DM's `memory_context`).
    """

    def __call__(
        self,
        text: str,
        *,
        top_k: int,
    ) -> tuple[list[MemoryCitation], list[MemoryCitation]]: ...


class DMTurnResult(BaseModel):
    narration: str
    turn_id: int
    attempts: int  # 1 = pass-first-try; N = pass-after-(N-1)-retries
    # M7 G13: NPC turns spawned by DelegatedLine fan-out, in DM-emitted order.
    # Empty list = DM did not delegate (pre-M7 behavior). Forward reference
    # resolved in orchestrator/__init__.py via model_rebuild().
    npc_turns: list[NpcTurnResult] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


class ValidatorExhaustedError(Exception):
    """All attempts (1 + max_retries) failed validation."""

    def __init__(self, *, last_fail: Fail, scene_id: int, attempt_count: int) -> None:
        super().__init__(
            f"validator exhausted after {attempt_count} attempts: "
            f"{last_fail.category}: {last_fail.reason}"
        )
        self.last_fail = last_fail
        self.scene_id = scene_id
        self.attempt_count = attempt_count


def _format_rejection(fail: Fail) -> str:
    parts = [
        "Your previous narration was rejected.",
        f"Category: {fail.category.value}.",
        f"Reason: {fail.reason}",
    ]
    if fail.citation is not None:
        c = fail.citation
        parts.append(f"Cited rule: [{c.book} p. {c.page} \u00a7{c.section}] {c.text}")
    if fail.category == RejectionCategory.CANON_CONTRADICTION:
        # The validator's prompt instructs it to quote the contradicted canon
        # inside `fail.reason` verbatim, so the reason line above already
        # carries the canon text. The directive tells the DM to respect it.
        parts.append(
            "Rewrite the narration to be consistent with the quoted canon. "
            "Do not resolve checks; describe what is."
        )
    else:
        parts.append(
            "Rewrite the narration, correcting this specifically. "
            "Do not resolve checks; describe what is and let the engine resolve mechanics."
        )
    return " ".join(parts)


def _citation_fields(fail: Fail) -> tuple[str | None, int | None, str | None]:
    if fail.citation is None:
        return None, None, None
    return fail.citation.book, fail.citation.page, fail.citation.section


def _select_relevant_npcs(
    active: list[NPC],
    *,
    scene_description: str,
    player_input: str | None,
    limit: int | None,
) -> list[NPC]:
    """Pick the most scene-relevant NPCs when the campaign has many.

    Returns a subset of `active` sorted by relevance-descending, capped at
    `limit`. When `limit` is None or `len(active) <= limit`, returns the
    full list unchanged (cheap, no allocations beyond sort).

    Relevance is a pure text-match heuristic -- no embedder call:
    - +3 if the NPC's display name appears in the scene description.
    - +3 if it appears in player_input.
    - +2 if the slug appears in scene_description (e.g. "maya's office").
    - +2 if the slug appears in player_input.
    - Ties broken alphabetically by slug for determinism.

    NPCs with score=0 (no text evidence they're relevant) fill remaining
    slots in alphabetical order -- the DM needs SOMEONE to know about
    even in a scene where no one's name happens to be mentioned.

    Cheap enough to run every turn. When campaigns outgrow this
    (e.g. 100+ NPCs or weirdly non-English text), an embedder-based
    relevance score is the obvious upgrade path.
    """
    if limit is None or len(active) <= limit:
        return list(active)

    scene_lower = scene_description.lower()
    player_lower = (player_input or "").lower()

    def score(npc: NPC) -> int:
        s = 0
        name_lower = npc.name.lower()
        slug_lower = npc.slug.lower()
        if name_lower in scene_lower:
            s += 3
        if name_lower in player_lower:
            s += 3
        if slug_lower in scene_lower:
            s += 2
        if slug_lower in player_lower:
            s += 2
        return s

    scored = sorted(active, key=lambda n: (-score(n), n.slug))
    return scored[:limit]


def run_dm_turn(
    *,
    request: DMRequest,
    dm_agent: DMAgent,
    validator_agent: ValidatorAgent,
    rag_query: RAGQueryFn,
    engine: Engine,
    scene_id: int,
    session_id: int,
    campaign_slug: str,
    max_retries: int,
    memory_query: MemoryQueryFn | None = None,
    summarizer_agent: SummarizerAgent | None = None,
    memory_store: CampaignMemoryStore | None = None,
    embedder: Embedder | None = None,
    summarize_threshold: int = 4000,
    memory_top_k: int = 6,
    npc_agent_factory: NpcAgentFactory | None = None,
    trace: TraceWriter | None = None,
    trace_path: str | None = None,
    npc_context_limit: int | None = None,
) -> DMTurnResult:
    """Run one narrate turn with a bounded rejection-retry loop.

    Max total attempts = 1 + max_retries. On pass, persist a Turn and
    backfill turn_id on any ValidationAttempt rows from this sequence.
    On exhaust, raise ValidatorExhaustedError — no Turn written; orphan
    rows remain.

    Memory integration (D13):
    - `memory_query` (optional): called ONCE before the retry loop with
      `scene + player_input` as seed. Returns (episodic, semantic). The
      DM request is rebuilt with `memory_context = episodic + semantic`;
      the validator receives `canon_context = semantic only`.
    - `summarizer_agent` + `memory_store` + `embedder`: must be all-three
      or all-None. Raises `ValueError` on partial configuration so
      misconfigured callers fail fast instead of silently skipping
      summarization. Post-pass calls `maybe_summarize_scene`.
    - `session_id` + `campaign_slug` are required so the summarizer
      knows which session/campaign to write under. They are unused
      when all three summarizer deps are None.

    **Persistence note:** on a DM pass, `record_turn` +
    `backfill_validation_attempt_turn_ids` commit BEFORE the summarizer
    is called. A `SummarizerProtocolError` therefore propagates out of
    this function AFTER the Turn has already been persisted. Callers
    treating this raise as "nothing happened" will be wrong — check
    the DB state in that case.
    """
    # Fail fast on partial dependency configuration. Previously (M6) the rule
    # was "all three of summarizer_agent / memory_store / embedder, or none".
    # M7 G13 loosens this: NPC fan-out needs memory_store + embedder but not
    # a summarizer. The rule is now: if summarizer_agent is set, both memory
    # deps must also be set. memory_store + embedder without summarizer_agent
    # is fine (summarization is skipped at the call site).
    if summarizer_agent is not None and (memory_store is None or embedder is None):
        raise ValueError(
            "when summarizer_agent is set, memory_store and embedder must also be set; "
            f"got memory_store={memory_store is not None}, embedder={embedder is not None}"
        )

    # Single trace object for the whole turn (including NPC fan-outs). If the
    # caller didn't supply one, use a disabled no-op -- every event method is
    # safe to call without branching.
    t: TraceWriter = trace if trace is not None else null_trace_writer()

    # Derive trace_path from the writer if the caller didn't pass it explicitly.
    # A disabled writer has path=None, which correctly surfaces as trace_path=None
    # on the persisted Turn row.
    if trace_path is None and t.path is not None:
        trace_path = str(t.path)

    # Memory query: happens ONCE per turn, before the retry loop. The
    # scene and player input are fixed across retries, so the memory
    # context is too. `canon_ctx` is semantic-only (validator scope);
    # the DM sees episodic + semantic combined.
    canon_ctx: list[MemoryCitation] = []
    if memory_query is not None:
        memory_seed = request.scene_description
        if request.player_input:
            memory_seed = f"{memory_seed}\n{request.player_input}"
        t.memory_query(
            source="dm_turn_seed",
            memory_type="episodic+semantic",
            query_text=memory_seed,
            top_k=memory_top_k,
        )
        mem_start = time.monotonic()
        episodic_ctx, semantic_ctx = memory_query(memory_seed, top_k=memory_top_k)
        t.memory_query_result(
            results=[_cit(c) for c in episodic_ctx + semantic_ctx],
            latency_ms=int((time.monotonic() - mem_start) * 1000),
        )
        canon_ctx = semantic_ctx
        # Update the request with the combined memory context so
        # build_messages renders the ESTABLISHED CANON block.
        request = request.model_copy(update={"memory_context": episodic_ctx + semantic_ctx})

    # M7 G13: if a factory is present, fetch seeded NPCs and pass them to
    # the DM so it knows which named NPCs it may delegate dialog to. Empty
    # list when no NPCs are seeded -- identical to pre-M7 behavior.
    seeded_npc_rows: list[NPC] = []
    seeded_slugs: set[str] = set()
    if npc_agent_factory is not None:
        all_active = list_npcs(engine)  # list_npcs filters retired_at=NULL by default
        # Presence filter (M7.5 N+): when the campaign has more active NPCs
        # than the configured limit, pick the most scene-relevant subset
        # rather than flooding every DM prompt with the full roster.
        # Heuristic is cheap: name/slug literal match against scene + player
        # input, tie-broken alphabetically. Delegation still works against
        # the full `seeded_slugs` set below, so a DM that somehow names an
        # off-screen NPC still hits the pre-validator malformed path
        # cleanly rather than silently succeeding.
        seeded_npc_rows = _select_relevant_npcs(
            all_active,
            scene_description=request.scene_description,
            player_input=request.player_input,
            limit=npc_context_limit,
        )
        seeded_slugs = {n.slug for n in all_active}
        if seeded_npc_rows:
            request = request.model_copy(
                update={
                    "seeded_npcs": [
                        NpcSummary(
                            slug=n.slug,
                            name=n.name,
                            role=n.role,
                            pronouns=n.pronouns,
                            personality_notes=n.personality_notes,
                        )
                        for n in seeded_npc_rows
                    ]
                }
            )
            # M7.5 G: pull ALL semantic facts about seeded NPCs (by exact
            # subject match, not vector similarity) and union them into
            # canon_ctx. This is the always-on canon path for dossier
            # facts -- they must appear whether or not the scene text's
            # similarity search happens to surface them.
            if memory_store is not None:
                subject_names = [n.name for n in seeded_npc_rows]
                t.memory_query(
                    source="query_by_subjects",
                    memory_type="semantic",
                    subjects=subject_names,
                )
                sub_start = time.monotonic()
                subject_facts = memory_semantic.query_by_subjects(subject_names, store=memory_store)
                t.memory_query_result(
                    results=[_cit(c) for c in subject_facts],
                    latency_ms=int((time.monotonic() - sub_start) * 1000),
                )
                # Dedupe by chroma_id against any similarity hits already
                # in canon_ctx (which came from memory_query).
                existing_ids = {c.chroma_id for c in canon_ctx}
                canon_ctx = list(canon_ctx) + [
                    f for f in subject_facts if f.chroma_id not in existing_ids
                ]
                # The DM also wants these in its memory_context so it can
                # respect them when narrating. Merge (not replace) with
                # whatever memory_query already put there.
                existing_dm_ids = {c.chroma_id for c in request.memory_context}
                request = request.model_copy(
                    update={
                        "memory_context": list(request.memory_context)
                        + [f for f in subject_facts if f.chroma_id not in existing_dm_ids]
                    }
                )

    # Build history AFTER the memory-context injection -- the system +
    # user messages need to include the canon block on attempt 1.
    max_attempts = 1 + max_retries
    history: list[ChatMessage] = list(dm_agent.build_messages(request))
    recorded_ordinals: list[int] = []
    last_fail: Fail | None = None

    for attempt_idx in range(1, max_attempts + 1):
        # Attempt 1: history is [system, user].
        # Attempt 2+: history already has prior (assistant, user) pairs appended.
        # Call chat_fn directly so we retain the raw text if parse_response
        # raises AgentError. Forward the DM agent's configured response_format
        # (json_object in M7) so the API enforces JSON shape server-side.
        t.llm_call(
            role="dm",
            model=dm_agent.model,
            temperature=dm_agent.temperature,
            max_tokens=dm_agent.max_tokens,
            response_format=dm_agent.response_format,
            messages=[{"role": m.role, "content": m.content} for m in history],
            attempt_ordinal=attempt_idx,
        )
        dm_call_start = time.monotonic()
        raw_response = dm_agent.chat_fn(
            model=dm_agent.model,
            messages=history,
            temperature=dm_agent.temperature,
            max_tokens=dm_agent.max_tokens,
            response_format=dm_agent.response_format,
        )
        raw_text = raw_response.content
        t.llm_response(
            role="dm",
            raw_content=raw_text,
            stripped_content=strip_json_fences(raw_text),
            prompt_tokens=raw_response.prompt_tokens,
            completion_tokens=raw_response.completion_tokens,
            finish_reason=raw_response.finish_reason,
            latency_ms=int((time.monotonic() - dm_call_start) * 1000),
            attempt_ordinal=attempt_idx,
        )

        try:
            dm_response = dm_agent.parse_response(raw_text, request)
            narration = dm_response.narration
        except AgentError as exc:
            t.parse_result(
                role="dm",
                status="error",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            malformed_fail = Fail(
                category=RejectionCategory.MALFORMED,
                reason=f"DM returned empty or unparseable output: {exc}",
                citation=None,
            )
            last_fail = malformed_fail
            record_validation_attempt(
                engine,
                scene_id=scene_id,
                attempt_ordinal=attempt_idx,
                rejected_narration=raw_text,
                category=malformed_fail.category.value,
                reason=malformed_fail.reason,
                citation_book=None,
                citation_page=None,
                citation_section=None,
                validator_model=validator_agent.model,
            )
            t.state_write(
                table="validation_attempt",
                op="insert",
                row={
                    "attempt_ordinal": attempt_idx,
                    "category": malformed_fail.category.value,
                    "reason": malformed_fail.reason,
                },
            )
            recorded_ordinals.append(attempt_idx)
            history.append(ChatMessage(role="assistant", content=raw_text))
            history.append(ChatMessage(role="user", content=_format_rejection(malformed_fail)))
            continue

        t.parse_result(
            role="dm",
            status="success",
            parsed=dm_response.model_dump(mode="json"),
        )

        # M7 G13: pre-check delegated_lines references unseeded NPC slugs.
        # This runs BEFORE the validator so a hallucinated slug fails fast
        # through the existing MALFORMED retry path.
        emitted_slugs = [line.npc_slug for line in dm_response.delegated_lines]
        unseeded = [s for s in emitted_slugs if s not in seeded_slugs]
        t.delegation_slug_check(
            slugs_emitted=emitted_slugs,
            seeded_slugs=sorted(seeded_slugs),
            unknown_slugs=unseeded,
        )
        if unseeded:
            malformed_fail = Fail(
                category=RejectionCategory.MALFORMED,
                reason=(
                    "DM delegated to NPC slug(s) with no seeded NPC row: "
                    f"{', '.join(sorted(unseeded))}. Only seeded NPCs may be "
                    "addressed via delegated_lines."
                ),
                citation=None,
            )
            last_fail = malformed_fail
            record_validation_attempt(
                engine,
                scene_id=scene_id,
                attempt_ordinal=attempt_idx,
                rejected_narration=raw_text,
                category=malformed_fail.category.value,
                reason=malformed_fail.reason,
                citation_book=None,
                citation_page=None,
                citation_section=None,
                validator_model=validator_agent.model,
            )
            t.state_write(
                table="validation_attempt",
                op="insert",
                row={
                    "attempt_ordinal": attempt_idx,
                    "category": malformed_fail.category.value,
                    "reason": malformed_fail.reason,
                },
            )
            recorded_ordinals.append(attempt_idx)
            history.append(ChatMessage(role="assistant", content=raw_text))
            history.append(ChatMessage(role="user", content=_format_rejection(malformed_fail)))
            continue

        # RAG for validator rules lookup. Traced around.
        t.rag_query(
            source="validator_rules",
            text=narration,
            chunk_types=["rules"],
            top_k=6,
            embedder_model="(closure)",
        )
        rag_start = time.monotonic()
        citations = rag_query(narration, chunk_types=["rules"], top_k=6)
        t.rag_query_result(
            results=[_rag_cit(c) for c in citations],
            latency_ms=int((time.monotonic() - rag_start) * 1000),
        )

        # Validator: call chat_fn directly (mirroring the DM path) so we can
        # capture the raw completion for persistence and tracing. The validator
        # agent's build_messages and parse_response still own prompt assembly
        # and JSON parsing -- we just unroll the invoke() wrapper.
        validator_request = ValidatorRequest(
            scene_description=request.scene_description,
            player_input=request.player_input,
            dm_narration=narration,
            rag_context=citations,
            canon_context=canon_ctx,
            # M7.5 N+: feed the active seeded-NPC list so the validator
            # can catch DM inline-voicing (meta_break). In NPC mode the
            # check doesn't apply (see validator system prompt).
            seeded_npcs=[(n.slug, n.name) for n in seeded_npc_rows],
        )
        val_messages = validator_agent.build_messages(validator_request)
        t.llm_call(
            role="validator",
            model=validator_agent.model,
            temperature=validator_agent.temperature,
            max_tokens=validator_agent.max_tokens,
            response_format=validator_agent.response_format,
            messages=[{"role": m.role, "content": m.content} for m in val_messages],
            attempt_ordinal=attempt_idx,
        )
        val_call_start = time.monotonic()
        raw_val_response = validator_agent.chat_fn(
            model=validator_agent.model,
            messages=val_messages,
            temperature=validator_agent.temperature,
            max_tokens=validator_agent.max_tokens,
            response_format=validator_agent.response_format,
        )
        raw_val_text = raw_val_response.content
        t.llm_response(
            role="validator",
            raw_content=raw_val_text,
            stripped_content=strip_json_fences(raw_val_text),
            prompt_tokens=raw_val_response.prompt_tokens,
            completion_tokens=raw_val_response.completion_tokens,
            finish_reason=raw_val_response.finish_reason,
            latency_ms=int((time.monotonic() - val_call_start) * 1000),
            attempt_ordinal=attempt_idx,
        )
        try:
            verdict_response = validator_agent.parse_response(raw_val_text, validator_request)
        except ValidatorProtocolError:
            t.parse_result(
                role="validator",
                status="error",
                error_type="ValidatorProtocolError",
                error_message=raw_val_text[:500],
            )
            raise
        t.parse_result(
            role="validator",
            status="success",
            parsed=verdict_response.model_dump(mode="json"),
        )

        # M7.5 N brute-force: if the validator's final reasoning declares
        # consistency but it still emitted Fail, trust the reasoning (m75-drift
        # recovery). Emit a trace event so we can audit how often this fires.
        if verdict_response.is_self_contradictory():
            assert isinstance(verdict_response.verdict, Fail)
            t.event(
                "validator_drift_detected",
                attempt_ordinal=attempt_idx,
                speaker_mode="dm",
                original_verdict="fail",
                original_category=verdict_response.verdict.category.value,
                original_reason=verdict_response.verdict.reason,
                downgraded_to="pass",
                reasoning_tail=verdict_response.reasoning[-240:],
            )
            verdict_response = verdict_response.model_copy(update={"verdict": Pass()})

        if isinstance(verdict_response.verdict, Pass):
            t.validator_verdict(
                attempt_ordinal=attempt_idx,
                speaker_mode="dm",
                speaker_npc_slug=None,
                verdict="pass",
                category=None,
                reason=None,
                citation=None,
                reasoning=verdict_response.reasoning,
            )
            turn = record_turn(
                engine,
                scene_id=scene_id,
                player_input=request.player_input,
                narration=narration,
                model=dm_agent.model,
                prompt_tokens=raw_response.prompt_tokens,
                completion_tokens=raw_response.completion_tokens,
                finish_reason=raw_response.finish_reason,
                speaker_npc_slug=None,
                trace_path=trace_path,
            )
            assert turn.id is not None
            t.state_write(
                table="turn",
                op="insert",
                row={
                    "turn_id": turn.id,
                    "ordinal": turn.ordinal,
                    "speaker_npc_slug": None,
                    "narration_preview": narration[:200],
                    "trace_path": trace_path,
                },
            )
            if recorded_ordinals:
                backfill_validation_attempt_turn_ids(
                    engine,
                    scene_id=scene_id,
                    turn_id=turn.id,
                    attempt_ordinals=recorded_ordinals,
                )

            # M7 G13: fan out one NPC turn per DelegatedLine. Each result
            # records its own Turn row with speaker_npc_slug; if any
            # ValidatorExhaustedError surfaces from run_npc_turn it bubbles
            # up and fails the whole DM-turn call (an NPC we can't validate
            # is a campaign-integrity problem, not partial success).
            npc_turns: list[NpcTurnResult] = []
            if (
                dm_response.delegated_lines
                and npc_agent_factory is not None
                and memory_store is not None
                and embedder is not None
            ):
                # Local import avoids the circular dep with run_npc_turn
                # (which itself imports from this module).
                from chrome_and_neon.orchestrator.run_npc_turn import run_npc_turn

                # Accumulate prior NPC lines so later NPCs in THIS turn can
                # react naturally to what earlier NPCs just said. Empty on
                # the first delegation of a turn; grows by one per NPC pass.
                prior_npc_lines: list[tuple[str, str, str]] = []
                for line in dm_response.delegated_lines:
                    npc = get_npc_by_slug(engine, line.npc_slug)
                    # Unseeded slugs were caught in the pre-check above --
                    # if we reach here, the row must exist.
                    assert npc is not None, f"post-pass: NPC row missing for slug {line.npc_slug!r}"
                    npc_agent = npc_agent_factory(npc)
                    npc_result = run_npc_turn(
                        npc=npc,
                        npc_agent=npc_agent,
                        dm_narration=narration,
                        player_input=request.player_input,
                        delegation_context=line.context,
                        validator_agent=validator_agent,
                        rag_query=rag_query,
                        engine=engine,
                        memory_store=memory_store,
                        embedder=embedder,
                        scene_id=scene_id,
                        session_id=session_id,
                        campaign_slug=campaign_slug,
                        scene_description=request.scene_description,
                        max_retries=max_retries,
                        canon_ctx=canon_ctx,
                        memory_top_k=memory_top_k,
                        trace=t,
                        prior_npc_lines=list(prior_npc_lines),
                    )
                    npc_turns.append(npc_result)
                    prior_npc_lines.append((npc.slug, npc.name, npc_result.dialog))

            # Post-pass summarizer trigger. Runs AFTER the last NPC turn
            # (if any) so the summarizer sees all turns of this narrate
            # call in order. All three deps must be configured; otherwise
            # skip silently (M5-compatible path).
            if summarizer_agent is not None and memory_store is not None and embedder is not None:
                maybe_summarize_scene(
                    engine=engine,
                    memory_store=memory_store,
                    embedder=embedder,
                    summarizer_agent=summarizer_agent,
                    campaign_slug=campaign_slug,
                    session_id=session_id,
                    scene_id=scene_id,
                    scene_description=request.scene_description,
                    threshold=summarize_threshold,
                    trace=t,
                )
            t.turn_end(
                final_status="passed",
                dm_attempts=attempt_idx,
                npc_turns_count=len(npc_turns),
                total_duration_ms=0,  # caller can compute via turn_start event
            )
            return DMTurnResult(
                narration=narration,
                turn_id=turn.id,
                attempts=attempt_idx,
                npc_turns=npc_turns,
            )

        # Fail path — record orphan, append retry context, loop.
        fail: Fail = verdict_response.verdict
        last_fail = fail
        book, page, section = _citation_fields(fail)
        citation_payload: dict[str, object] | None = None
        if fail.citation is not None:
            citation_payload = {
                "book": fail.citation.book,
                "page": fail.citation.page,
                "section": fail.citation.section,
                "text": fail.citation.text,
            }
        t.validator_verdict(
            attempt_ordinal=attempt_idx,
            speaker_mode="dm",
            speaker_npc_slug=None,
            verdict="fail",
            category=fail.category.value,
            reason=fail.reason,
            citation=citation_payload,
            reasoning=verdict_response.reasoning,
        )
        record_validation_attempt(
            engine,
            scene_id=scene_id,
            attempt_ordinal=attempt_idx,
            rejected_narration=narration,
            category=fail.category.value,
            reason=fail.reason,
            citation_book=book,
            citation_page=page,
            citation_section=section,
            validator_model=validator_agent.model,
            validator_reasoning=verdict_response.reasoning,
            raw_validator_completion=raw_val_text,
        )
        t.state_write(
            table="validation_attempt",
            op="insert",
            row={
                "attempt_ordinal": attempt_idx,
                "category": fail.category.value,
                "reason": fail.reason,
            },
        )
        recorded_ordinals.append(attempt_idx)

        # Multi-turn retry: append rejected assistant turn + rejection directive.
        history.append(ChatMessage(role="assistant", content=narration))
        history.append(ChatMessage(role="user", content=_format_rejection(fail)))

    assert last_fail is not None
    t.turn_end(
        final_status="exhausted",
        dm_attempts=max_attempts,
        npc_turns_count=0,
        total_duration_ms=0,
    )
    raise ValidatorExhaustedError(
        last_fail=last_fail, scene_id=scene_id, attempt_count=max_attempts
    )
