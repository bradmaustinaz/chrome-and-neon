"""One NPC-voiced dialog turn at the DM's delegation (M7 G11).

Called from `run_dm_turn` for each `DelegatedLine` in a validated
`DMResponse`. Mirrors `run_dm_turn` structurally:

- NPC own memory query (uses `memory/character.query` with the NPC's slug).
- RAG query for persona grounding (npc_dossier + lore chunks).
- Validator retry loop with `speaker_mode="npc"`.
- `record_turn(..., speaker_npc_slug=<slug>)` on pass.
- Optional in-turn write of a one-sentence `self_observation` to
  character memory -- the only per-turn memory write NPCs are permitted
  (per CLAUDE.md "NPCs write to their own character memory only").

Structurally exactly mirrors `run_dm_turn`'s retry loop -- same
ValidatorExhaustedError, same orphan / backfill semantics, same
MALFORMED-on-AgentError handling.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy import Engine

from chrome_and_neon.agents.base import AgentError, strip_json_fences
from chrome_and_neon.agents.npc import NPCAgent, NPCRequest
from chrome_and_neon.agents.validator import (
    Fail,
    Pass,
    RejectionCategory,
    ValidatorAgent,
    ValidatorProtocolError,
    ValidatorRequest,
)
from chrome_and_neon.memory import character as memory_character
from chrome_and_neon.memory.query import MemoryCitation
from chrome_and_neon.memory.store import CampaignMemoryStore
from chrome_and_neon.openrouter import ChatMessage
from chrome_and_neon.orchestrator.run_dm_turn import (
    RAGQueryFn,
    ValidatorExhaustedError,
    _citation_fields,
    _format_rejection,
)
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.state.models import NPC
from chrome_and_neon.state.repo import (
    backfill_validation_attempt_turn_ids,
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

__all__ = ["NpcTurnResult", "run_npc_turn"]


class NpcTurnResult(BaseModel):
    """One NPC-voiced Turn row + the NPCResponse that produced it."""

    dialog: str
    stage_direction: str | None
    self_observation: str | None
    turn_id: int
    attempts: int
    speaker_npc_slug: str


def run_npc_turn(
    *,
    npc: NPC,
    npc_agent: NPCAgent,
    dm_narration: str,
    player_input: str | None,
    delegation_context: str,
    validator_agent: ValidatorAgent,
    rag_query: RAGQueryFn,
    engine: Engine,
    memory_store: CampaignMemoryStore,
    embedder: Embedder,
    scene_id: int,
    session_id: int,
    campaign_slug: str,
    scene_description: str,
    max_retries: int,
    canon_ctx: list[MemoryCitation],
    memory_top_k: int = 6,
    trace: TraceWriter | None = None,
    prior_npc_lines: list[tuple[str, str, str]] | None = None,
) -> NpcTurnResult:
    """Run one NPC-voiced turn with a bounded validator-retry loop.

    `canon_ctx` is the semantic canon the DM turn already queried (passed
    through so the NPC validator sees the same campaign canon as the DM
    validator did). The NPC's own character memory is appended to that
    canon for validator purposes -- the NPC contradicting its own prior
    observations is a canon_contradiction.

    Mirrors `run_dm_turn` exactly for the retry flow, including MALFORMED
    synthesis on AgentError, orphan ValidationAttempt rows on rejection,
    and backfill on pass. Unused session_id argument kept for parity with
    run_dm_turn's signature (orchestrator threading).
    """
    _ = session_id  # reserved for future per-session hooks

    t: TraceWriter = trace if trace is not None else null_trace_writer()
    t.npc_turn_start(
        npc_slug=npc.slug,
        npc_id=npc.id,
        delegation_context=delegation_context,
    )

    # Query the NPC's own memory. Seed with delegation + player input since
    # those describe "what's being asked of the NPC this beat".
    memory_seed_parts = [delegation_context]
    if player_input:
        memory_seed_parts.append(player_input)
    memory_seed = " ".join(memory_seed_parts)
    t.memory_query(
        source=f"npc:{npc.slug}:own_memory",
        memory_type="character",
        query_text=memory_seed,
        npc_id=npc.slug,
        top_k=memory_top_k,
    )
    mem_start = time.monotonic()
    npc_memory: list[MemoryCitation] = memory_character.query(
        memory_seed,
        npc.slug,
        top_k=memory_top_k,
        embedder=embedder,
        store=memory_store,
    )
    t.memory_query_result(
        results=[_cit(c) for c in npc_memory],
        latency_ms=int((time.monotonic() - mem_start) * 1000),
    )

    # RAG: persona grounding from npc_dossier + lore chunks. Use the
    # delegation context (what the NPC should address) as the seed.
    t.rag_query(
        source=f"npc:{npc.slug}:persona",
        text=delegation_context,
        chunk_types=["npc_dossier", "lore"],
        top_k=memory_top_k,
        embedder_model="(closure)",
    )
    rag_start = time.monotonic()
    rag_ctx = rag_query(delegation_context, chunk_types=["npc_dossier", "lore"], top_k=memory_top_k)
    t.rag_query_result(
        results=[_rag_cit(c) for c in rag_ctx],
        latency_ms=int((time.monotonic() - rag_start) * 1000),
    )

    # Validator canon for NPC mode = DM's semantic canon + NPC's own
    # observations. Contradicting either is a canon_contradiction.
    canon_for_validator = list(canon_ctx) + list(npc_memory)

    base_request = NPCRequest(
        npc_slug=npc.slug,
        npc_name=npc.name,
        npc_role=npc.role,
        npc_pronouns=npc.pronouns,
        npc_dossier=npc.dossier_text,
        scene_description=scene_description,
        dm_narration=dm_narration,
        player_input=player_input,
        delegation_context=delegation_context,
        memory_context=npc_memory,
        canon_context=canon_ctx,
        rag_context=rag_ctx,
        prior_npc_lines=prior_npc_lines or [],
    )

    max_attempts = 1 + max_retries
    history: list[ChatMessage] = list(npc_agent.build_messages(base_request))
    recorded_ordinals: list[int] = []
    last_fail: Fail | None = None

    for attempt_idx in range(1, max_attempts + 1):
        # Forward the NPC agent's configured `response_format` rather than
        # hard-coding. CLAUDE.md convention: orchestrator chat_fn call sites
        # must mirror the agent's own mode so per-agent overrides (e.g. a
        # future text-mode NPC variant) don't silently diverge.
        t.llm_call(
            role="npc",
            model=npc_agent.model,
            temperature=npc_agent.temperature,
            max_tokens=npc_agent.max_tokens,
            response_format=npc_agent.response_format,
            messages=[{"role": m.role, "content": m.content} for m in history],
            attempt_ordinal=attempt_idx,
            speaker_npc_slug=npc.slug,
        )
        npc_call_start = time.monotonic()
        raw_response = npc_agent.chat_fn(
            model=npc_agent.model,
            messages=history,
            temperature=npc_agent.temperature,
            max_tokens=npc_agent.max_tokens,
            response_format=npc_agent.response_format,
        )
        raw_text = raw_response.content
        t.llm_response(
            role="npc",
            raw_content=raw_text,
            stripped_content=strip_json_fences(raw_text),
            prompt_tokens=raw_response.prompt_tokens,
            completion_tokens=raw_response.completion_tokens,
            finish_reason=raw_response.finish_reason,
            latency_ms=int((time.monotonic() - npc_call_start) * 1000),
            attempt_ordinal=attempt_idx,
            speaker_npc_slug=npc.slug,
        )

        try:
            npc_response = npc_agent.parse_response(raw_text, base_request)
            dialog = npc_response.dialog
        except AgentError as exc:
            t.parse_result(
                role="npc",
                status="error",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            malformed_fail = Fail(
                category=RejectionCategory.MALFORMED,
                reason=f"NPC returned empty or unparseable output: {exc}",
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
                    "speaker_npc_slug": npc.slug,
                    "category": malformed_fail.category.value,
                    "reason": malformed_fail.reason,
                },
            )
            recorded_ordinals.append(attempt_idx)
            history.append(ChatMessage(role="assistant", content=raw_text))
            history.append(ChatMessage(role="user", content=_format_rejection(malformed_fail)))
            continue

        t.parse_result(
            role="npc",
            status="success",
            parsed=npc_response.model_dump(mode="json"),
        )

        # RAG for validator rule context: NPC dialog is still subject to
        # rule-contradiction checks, so pull rules chunks for validation.
        t.rag_query(
            source="validator_rules",
            text=dialog,
            chunk_types=["rules"],
            top_k=memory_top_k,
            embedder_model="(closure)",
        )
        val_rag_start = time.monotonic()
        rag_for_validator = rag_query(dialog, chunk_types=["rules"], top_k=memory_top_k)
        t.rag_query_result(
            results=[_rag_cit(c) for c in rag_for_validator],
            latency_ms=int((time.monotonic() - val_rag_start) * 1000),
        )

        validator_request = ValidatorRequest(
            scene_description=scene_description,
            player_input=player_input,
            dm_narration=dialog,  # validator's "text to validate" slot
            rag_context=rag_for_validator,
            canon_context=canon_for_validator,
            speaker_mode="npc",
            speaker_npc_slug=npc.slug,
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
            speaker_npc_slug=npc.slug,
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
            speaker_npc_slug=npc.slug,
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

        # M7.5 N brute-force: drift-Fail downgrade (see run_dm_turn for rationale).
        if verdict_response.is_self_contradictory():
            assert isinstance(verdict_response.verdict, Fail)
            t.event(
                "validator_drift_detected",
                attempt_ordinal=attempt_idx,
                speaker_mode="npc",
                speaker_npc_slug=npc.slug,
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
                speaker_mode="npc",
                speaker_npc_slug=npc.slug,
                verdict="pass",
                category=None,
                reason=None,
                citation=None,
                reasoning=verdict_response.reasoning,
            )
            turn = record_turn(
                engine,
                scene_id=scene_id,
                player_input=player_input,
                narration=dialog,
                model=npc_agent.model,
                prompt_tokens=raw_response.prompt_tokens,
                completion_tokens=raw_response.completion_tokens,
                finish_reason=raw_response.finish_reason,
                speaker_npc_slug=npc.slug,
                trace_path=str(t.path) if t.path else None,
            )
            assert turn.id is not None
            t.state_write(
                table="turn",
                op="insert",
                row={
                    "turn_id": turn.id,
                    "ordinal": turn.ordinal,
                    "speaker_npc_slug": npc.slug,
                    "narration_preview": dialog[:200],
                },
            )
            if recorded_ordinals:
                backfill_validation_attempt_turn_ids(
                    engine,
                    scene_id=scene_id,
                    turn_id=turn.id,
                    attempt_ordinals=recorded_ordinals,
                )

            # NPCs may write ONE about_pc observation per validated turn
            # (per CLAUDE.md: "NPCs write to their own character memory only").
            # Scene-end summarizer still owns the durable consolidation.
            character_write_payload: dict[str, object] | None = None
            if npc_response.self_observation:
                memory_character.write_observation(
                    engine=engine,
                    store=memory_store,
                    embedder=embedder,
                    campaign_slug=campaign_slug,
                    npc_id=npc.slug,
                    scene_id=scene_id,
                    observation_kind="about_pc",
                    observation_text=npc_response.self_observation,
                    created_at=datetime.now(UTC),
                )
                character_write_payload = {
                    "npc_id": npc.slug,
                    "observation_kind": "about_pc",
                    "text": npc_response.self_observation,
                }

            t.npc_final(
                npc_slug=npc.slug,
                turn_id=turn.id,
                total_attempts=attempt_idx,
                self_observation=npc_response.self_observation,
                character_memory_write=character_write_payload,
            )

            return NpcTurnResult(
                dialog=dialog,
                stage_direction=npc_response.stage_direction,
                self_observation=npc_response.self_observation,
                turn_id=turn.id,
                attempts=attempt_idx,
                speaker_npc_slug=npc.slug,
            )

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
            speaker_mode="npc",
            speaker_npc_slug=npc.slug,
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
            rejected_narration=dialog,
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
                "speaker_npc_slug": npc.slug,
                "category": fail.category.value,
                "reason": fail.reason,
            },
        )
        recorded_ordinals.append(attempt_idx)

        history.append(ChatMessage(role="assistant", content=dialog))
        history.append(ChatMessage(role="user", content=_format_rejection(fail)))

    assert last_fail is not None
    raise ValidatorExhaustedError(
        last_fail=last_fail, scene_id=scene_id, attempt_count=max_attempts
    )
