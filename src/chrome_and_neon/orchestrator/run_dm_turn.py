"""One DM narrate turn: DM -> RAG -> validator -> retry -> persist.

Only resident of `orchestrator/` in M5. Owns the rejection-retry loop,
the multi-turn history assembly for retries (Task 10), and the
ValidationAttempt persistence including orphaned rows on exhaustion
(Task 10).

Transient chat errors are handled one layer deeper (see
`openrouter.with_transient_retries`). By the time this function sees a
chat_fn exception, it's not transient — it should propagate.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel
from sqlalchemy import Engine

from chrome_and_neon.agents.base import AgentError
from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import (
    Fail,
    Pass,
    RejectionCategory,
    ValidatorAgent,
    ValidatorRequest,
    ValidatorResponse,
)
from chrome_and_neon.openrouter import ChatMessage
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.repo import (
    backfill_validation_attempt_turn_ids,
    record_turn,
    record_validation_attempt,
)

__all__ = [
    "DMTurnResult",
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
    max_retries: int,
) -> DMTurnResult:
    """Run one narrate turn with a bounded rejection-retry loop.

    Max total attempts = 1 + max_retries. On pass, persist a Turn and
    backfill turn_id on any ValidationAttempt rows from this sequence.
    On exhaust, raise ValidatorExhaustedError — no Turn written; orphan
    rows remain.
    """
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
            )
        )

        if isinstance(verdict_response.verdict, Pass):
            turn = record_turn(
                engine,
                scene_id=scene_id,
                player_input=request.player_input,
                narration=narration,
                model=dm_agent.model,
            )
            assert turn.id is not None
            if recorded_ordinals:
                backfill_validation_attempt_turn_ids(
                    engine,
                    scene_id=scene_id,
                    turn_id=turn.id,
                    attempt_ordinals=recorded_ordinals,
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
