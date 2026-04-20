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

from typing import Protocol

from pydantic import BaseModel
from sqlalchemy import Engine

from chrome_and_neon.agents.base import AgentError
from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.summarizer import SummarizerAgent
from chrome_and_neon.agents.validator import (
    Fail,
    Pass,
    RejectionCategory,
    ValidatorAgent,
    ValidatorRequest,
    ValidatorResponse,
)
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.openrouter import ChatMessage
from chrome_and_neon.orchestrator.summarize_scene import maybe_summarize_scene
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.repo import (
    backfill_validation_attempt_turn_ids,
    record_turn,
    record_validation_attempt,
)

__all__ = [
    "DMTurnResult",
    "MemoryQueryFn",
    "RAGQueryFn",
    "ValidatorExhaustedError",
    "run_dm_turn",
]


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
    # Fail fast on partial summarizer configuration. All-three or all-None.
    _configured = [summarizer_agent is not None, memory_store is not None, embedder is not None]
    if any(_configured) and not all(_configured):
        raise ValueError(
            "summarizer_agent, memory_store, and embedder must all be set or all be None; "
            f"got summarizer_agent={summarizer_agent is not None}, "
            f"memory_store={memory_store is not None}, embedder={embedder is not None}"
        )

    # Memory query: happens ONCE per turn, before the retry loop. The
    # scene and player input are fixed across retries, so the memory
    # context is too. `canon_ctx` is semantic-only (validator scope);
    # the DM sees episodic + semantic combined.
    canon_ctx: list[MemoryCitation] = []
    if memory_query is not None:
        memory_seed = request.scene_description
        if request.player_input:
            memory_seed = f"{memory_seed}\n{request.player_input}"
        episodic_ctx, semantic_ctx = memory_query(memory_seed, top_k=memory_top_k)
        canon_ctx = semantic_ctx
        # Update the request with the combined memory context so
        # build_messages renders the ESTABLISHED CANON block.
        request = request.model_copy(update={"memory_context": episodic_ctx + semantic_ctx})

    # Build history AFTER the memory-context injection — the system +
    # user messages need to include the canon block on attempt 1.
    max_attempts = 1 + max_retries
    history: list[ChatMessage] = list(dm_agent.build_messages(request))
    recorded_ordinals: list[int] = []
    last_fail: Fail | None = None

    for attempt_idx in range(1, max_attempts + 1):
        # Attempt 1: history is [system, user].
        # Attempt 2+: history already has prior (assistant, user) pairs appended.
        # Call chat_fn directly so we retain the raw text if parse_response raises AgentError.
        raw_response = dm_agent.chat_fn(
            model=dm_agent.model,
            messages=history,
            temperature=dm_agent.temperature,
            max_tokens=dm_agent.max_tokens,
            response_format=None,
        )
        raw_text = raw_response.content

        try:
            dm_response = dm_agent.parse_response(raw_text, request)
            narration = dm_response.narration
        except AgentError as exc:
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
            recorded_ordinals.append(attempt_idx)
            history.append(ChatMessage(role="assistant", content=raw_text))
            history.append(ChatMessage(role="user", content=_format_rejection(malformed_fail)))
            continue

        citations = rag_query(narration, chunk_types=["rules"], top_k=6)
        verdict_response: ValidatorResponse = validator_agent.invoke(
            ValidatorRequest(
                scene_description=request.scene_description,
                player_input=request.player_input,
                dm_narration=narration,
                rag_context=citations,
                canon_context=canon_ctx,
            )
        )

        if isinstance(verdict_response.verdict, Pass):
            turn = record_turn(
                engine,
                scene_id=scene_id,
                player_input=request.player_input,
                narration=narration,
                model=dm_agent.model,
                prompt_tokens=raw_response.prompt_tokens,
                completion_tokens=raw_response.completion_tokens,
                finish_reason=raw_response.finish_reason,
            )
            assert turn.id is not None
            if recorded_ordinals:
                backfill_validation_attempt_turn_ids(
                    engine,
                    scene_id=scene_id,
                    turn_id=turn.id,
                    attempt_ordinals=recorded_ordinals,
                )

            # Post-pass summarizer trigger. All three deps must be
            # configured; otherwise skip silently (M5-compatible path).
            # Protocol errors propagate — they indicate misconfig, not
            # a transient issue; the DM turn is already persisted.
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
                )
            return DMTurnResult(narration=narration, turn_id=turn.id, attempts=attempt_idx)

        # Fail path — record orphan, append retry context, loop.
        fail: Fail = verdict_response.verdict
        last_fail = fail
        book, page, section = _citation_fields(fail)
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
        )
        recorded_ordinals.append(attempt_idx)

        # Multi-turn retry: append rejected assistant turn + rejection directive.
        history.append(ChatMessage(role="assistant", content=narration))
        history.append(ChatMessage(role="user", content=_format_rejection(fail)))

    assert last_fail is not None
    raise ValidatorExhaustedError(
        last_fail=last_fail, scene_id=scene_id, attempt_count=max_attempts
    )
