"""One DM narrate turn: DM -> RAG -> validator -> retry -> persist.

Only resident of `orchestrator/` in M5. Owns the rejection-retry loop,
the multi-turn history assembly for retries (Task 10), and the
ValidationAttempt persistence including orphaned rows on exhaustion
(Task 10).

Transient chat errors are handled one layer deeper (see
`openrouter.with_transient_retries`). By the time this function sees a
chat_fn exception, it's not transient — it should propagate.

Task 9 implements only the pass-first-try path; Tasks 10 + 11 add retry
and MALFORMED synthesis respectively.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel
from sqlalchemy import Engine

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.agents.validator import (
    Fail,
    ValidatorAgent,
    ValidatorRequest,
)
from chrome_and_neon.rag.query import Citation
from chrome_and_neon.state.repo import record_turn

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
    """Run one narrate turn. Pass-first-try only (retry loop comes in Task 10)."""
    narration_response = dm_agent.invoke(request)
    narration = narration_response.narration

    citations = rag_query(narration, chunk_types=["rules"], top_k=6)
    verdict_response = validator_agent.invoke(
        ValidatorRequest(
            scene_description=request.scene_description,
            player_input=request.player_input,
            dm_narration=narration,
            rag_context=citations,
        )
    )

    if isinstance(verdict_response.verdict, Fail):
        raise NotImplementedError("Retry handling lands in Task 10.")

    turn = record_turn(
        engine,
        scene_id=scene_id,
        player_input=request.player_input,
        narration=narration,
        model=dm_agent.model,
    )
    assert turn.id is not None
    return DMTurnResult(narration=narration, turn_id=turn.id, attempts=1)
