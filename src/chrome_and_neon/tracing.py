"""Per-turn tracing: JSONL event streams for full debug reconstruction.

Every DM turn (including its NPC fan-outs and scene-end summarizer, if any)
produces one append-only JSONL file at
`data/campaigns/<slug>/traces/turn_<id>.jsonl`. Each line is a structured
event with `ts` (wall-clock ISO8601), `elapsed_ms` (monotonic ms since
writer creation), `kind` (string), plus kind-specific payload fields.

See `docs/tracing.md` for the full event taxonomy, how to add a new event
kind, and how to wire tracing into a new agent.

Design invariants:
- Append-only. Events are written in call order. Readers reconstruct the
  timeline by reading top-to-bottom.
- Flush after every event. A crashed turn leaves a readable prefix on
  disk, which is the whole point of having traces.
- Best-effort. A serialization failure on one event logs a warning but
  does NOT raise and does NOT corrupt the file (subsequent events keep
  writing).
- Additive-only schema evolution. New event kinds may be added; existing
  kinds never remove or rename fields. See docs/tracing.md.
- Disabled mode (`path=None`) is a full no-op. Call sites can use the
  same writer object unconditionally without `if trace: ...` guards.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

__all__ = [
    "TraceWriter",
    "citation_payload",
    "iter_trace_events",
    "memory_citation_payload",
    "null_trace_writer",
]

_log = logging.getLogger(__name__)


def _json_default(obj: Any) -> str:
    """Fallback encoder for types json.dumps can't handle natively.

    Returns ``str(obj)`` rather than raising so one unserializable field
    doesn't drop the whole event. The warning path catches truly pathological
    cases (objects whose ``__repr__`` itself raises).
    """
    return str(obj)


def _git_commit() -> str:
    """Short HEAD commit hash, or 'unknown' if git isn't available."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _git_branch() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _git_dirty() -> bool:
    """True if the working tree has uncommitted changes.

    Persisted in every trace header -- a "dirty" trace is one produced
    by a checkout that doesn't match any pinned commit, which is
    important context when reading traces weeks later.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _package_version() -> str:
    # Never raise on metadata lookup -- missing package metadata (editable
    # installs, odd venvs) is not a reason to break tracing.
    try:
        from importlib.metadata import version

        return version("chrome-and-neon")
    except Exception:
        return "unknown"


class TraceWriter:
    """Writes one turn's events to a JSONL file.

    Use as a context manager or explicitly call `close()`. All event methods
    are no-ops when `path=None` (disabled mode).

    Construct once per DM turn. The header event is written automatically on
    construction and captures immutable turn context: turn_id, scene_id,
    config snapshot, git commit, player_input, scene_description. Subsequent
    events are recorded through `event(kind, **payload)` or the typed helper
    methods below (`memory_query`, `rag_query`, `llm_call`, etc.).

    Typed helper methods are equivalent to calling `event(kind, ...)` with
    the same payload -- they exist for IDE discoverability and to nudge call
    sites toward consistent field names. Adding new kinds for M8+ means
    adding a new helper method here AND documenting it in `docs/tracing.md`.
    """

    def __init__(
        self,
        *,
        path: Path | None,
        turn_id: int,
        scene_id: int,
        session_id: int,
        campaign_slug: str,
        player_input: str | None,
        scene_description: str,
        config_snapshot: dict[str, Any] | None = None,
        seeded_npcs: list[dict[str, Any]] | None = None,
    ) -> None:
        self._path = path
        self._enabled = path is not None
        self._start_monotonic = time.monotonic()
        self._file = None
        self._turn_id = turn_id
        self._scene_id = scene_id
        self._session_id = session_id
        self._campaign_slug = campaign_slug
        if self._enabled:
            assert path is not None
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")
            self._write_header(
                turn_id=turn_id,
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=campaign_slug,
                player_input=player_input,
                scene_description=scene_description,
                config_snapshot=config_snapshot or {},
                seeded_npcs=seeded_npcs or [],
            )

    def _write_header(
        self,
        *,
        turn_id: int,
        scene_id: int,
        session_id: int,
        campaign_slug: str,
        player_input: str | None,
        scene_description: str,
        config_snapshot: dict[str, Any],
        seeded_npcs: list[dict[str, Any]],
    ) -> None:
        self.event(
            "turn_start",
            turn_id=turn_id,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=campaign_slug,
            player_input=player_input,
            scene_description=scene_description,
            git_commit=_git_commit(),
            git_branch=_git_branch(),
            git_dirty=_git_dirty(),
            python_version=sys.version.split()[0],
            platform=platform.platform(terse=True),
            chrome_and_neon_version=_package_version(),
            config_snapshot=config_snapshot,
            seeded_npcs_db=seeded_npcs,
        )

    @property
    def path(self) -> Path | None:
        """The trace file path, or None in disabled mode."""
        return self._path

    @property
    def enabled(self) -> bool:
        return self._enabled

    # --- Core write path -----------------------------------------------

    def event(self, kind: str, **payload: Any) -> None:
        """Append one event. Best-effort; warns on serialization failure."""
        if not self._enabled or self._file is None:
            return
        try:
            line = json.dumps(
                {
                    "ts": datetime.now(UTC).isoformat(),
                    "elapsed_ms": int((time.monotonic() - self._start_monotonic) * 1000),
                    "kind": kind,
                    **payload,
                },
                default=_json_default,
                ensure_ascii=False,
            )
        except (TypeError, ValueError) as exc:
            _log.warning("tracing: failed to serialize event %r: %s", kind, exc)
            return
        try:
            self._file.write(line + "\n")
            self._file.flush()
        except OSError as exc:
            _log.warning("tracing: failed to write event %r: %s", kind, exc)

    # --- Typed helpers -------------------------------------------------
    # These mirror the taxonomy in docs/tracing.md. Adding a new event kind
    # for M8+: add a helper here, document it, wire it into the call site.

    def memory_query(
        self,
        *,
        source: str,
        memory_type: str,
        query_text: str | None = None,
        subjects: list[str] | None = None,
        npc_id: str | None = None,
        observation_kind: str | None = None,
        top_k: int | None = None,
    ) -> None:
        """Emit a `memory_query` event before a memory/chroma query runs."""
        self.event(
            "memory_query",
            source=source,
            memory_type=memory_type,
            query_text=query_text,
            subjects=subjects,
            npc_id=npc_id,
            observation_kind=observation_kind,
            top_k=top_k,
        )

    def memory_query_result(
        self,
        *,
        results: list[dict[str, Any]],
        latency_ms: int,
    ) -> None:
        """Emit a `memory_query_result` event with the records returned."""
        self.event("memory_query_result", results=results, latency_ms=latency_ms)

    def rag_query(
        self,
        *,
        source: str,
        text: str,
        chunk_types: list[str],
        top_k: int,
        embedder_model: str,
        embedder_dim: int | None = None,
    ) -> None:
        """Emit a `rag_query` event before a RAG retrieval runs."""
        self.event(
            "rag_query",
            source=source,
            text=text,
            chunk_types=chunk_types,
            top_k=top_k,
            embedder_model=embedder_model,
            embedder_dim=embedder_dim,
        )

    def rag_query_result(
        self,
        *,
        results: list[dict[str, Any]],
        latency_ms: int,
    ) -> None:
        """Emit a `rag_query_result` event with the chunks returned."""
        self.event("rag_query_result", results=results, latency_ms=latency_ms)

    def llm_call(
        self,
        *,
        role: str,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        messages: list[dict[str, str]],
        attempt_ordinal: int | None = None,
        speaker_npc_slug: str | None = None,
    ) -> None:
        """Emit an `llm_call` event just before invoking the chat API.

        `role` is one of "dm" | "validator" | "npc" | "summarizer" |
        "dossier_extractor" (or any new role added later).
        """
        self.event(
            "llm_call",
            role=role,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            messages=messages,
            attempt_ordinal=attempt_ordinal,
            speaker_npc_slug=speaker_npc_slug,
            prompt_char_len=sum(len(m.get("content", "")) for m in messages),
        )

    def llm_response(
        self,
        *,
        role: str,
        raw_content: str,
        stripped_content: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        finish_reason: str | None = None,
        latency_ms: int = 0,
        attempt_ordinal: int | None = None,
        speaker_npc_slug: str | None = None,
    ) -> None:
        """Emit an `llm_response` event with the raw completion text.

        Captures BOTH `raw_content` (exact bytes returned by the API) AND
        `stripped_content` (after `strip_json_fences`). Fence-wrapping drift
        is surfaced by a diff between the two.
        """
        self.event(
            "llm_response",
            role=role,
            raw_content=raw_content,
            stripped_content=stripped_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            attempt_ordinal=attempt_ordinal,
            speaker_npc_slug=speaker_npc_slug,
        )

    def parse_result(
        self,
        *,
        role: str,
        status: str,
        parsed: dict[str, Any] | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Emit a `parse_result` event: `status` is "success" | "error"."""
        self.event(
            "parse_result",
            role=role,
            status=status,
            parsed=parsed,
            error_type=error_type,
            error_message=error_message,
        )

    def validator_verdict(
        self,
        *,
        attempt_ordinal: int,
        speaker_mode: str,
        speaker_npc_slug: str | None,
        verdict: str,
        category: str | None,
        reason: str | None,
        citation: dict[str, Any] | None,
        reasoning: str,
        matched_drift_phrase: str | None = None,
    ) -> None:
        """Emit a `validator_verdict` event with the parsed outcome.

        `matched_drift_phrase` is non-None when Pydantic's
        `_SELF_CONTRADICTS_FAIL_RE` catches the "Fail verdict + reasoning
        says consistent" pattern -- load-bearing for diagnosing drift.
        """
        self.event(
            "validator_verdict",
            attempt_ordinal=attempt_ordinal,
            speaker_mode=speaker_mode,
            speaker_npc_slug=speaker_npc_slug,
            verdict=verdict,
            category=category,
            reason=reason,
            citation=citation,
            reasoning=reasoning,
            matched_drift_phrase=matched_drift_phrase,
        )

    def delegation_slug_check(
        self,
        *,
        slugs_emitted: list[str],
        seeded_slugs: list[str],
        unknown_slugs: list[str],
    ) -> None:
        """Emit a `delegation_slug_check` event.

        Non-empty `unknown_slugs` triggers a MALFORMED DM retry -- capturing
        the emitted vs seeded sets makes the root cause visible.
        """
        self.event(
            "delegation_slug_check",
            slugs_emitted=slugs_emitted,
            seeded_slugs=seeded_slugs,
            unknown_slugs=unknown_slugs,
        )

    def state_write(
        self,
        *,
        table: str,
        op: str,
        row: dict[str, Any],
    ) -> None:
        """Emit a `state_write` event. `op` is "insert" | "update"."""
        self.event("state_write", table=table, op=op, row=row)

    def npc_turn_start(
        self,
        *,
        npc_slug: str,
        npc_id: int | None,
        delegation_context: str,
    ) -> None:
        self.event(
            "npc_turn_start",
            npc_slug=npc_slug,
            npc_id=npc_id,
            delegation_context=delegation_context,
        )

    def npc_final(
        self,
        *,
        npc_slug: str,
        turn_id: int,
        total_attempts: int,
        self_observation: str | None,
        character_memory_write: dict[str, Any] | None,
    ) -> None:
        self.event(
            "npc_final",
            npc_slug=npc_slug,
            turn_id=turn_id,
            total_attempts=total_attempts,
            self_observation=self_observation,
            character_memory_write=character_memory_write,
        )

    def summarizer_threshold_check(
        self,
        *,
        unsummarized_token_sum: int,
        threshold: int,
        triggered: bool,
    ) -> None:
        self.event(
            "summarizer_threshold_check",
            unsummarized_token_sum=unsummarized_token_sum,
            threshold=threshold,
            triggered=triggered,
        )

    def summarizer_filter_results(
        self,
        *,
        dropped_npc_observations: list[dict[str, Any]],
        dropped_supersedes_ids: list[dict[str, Any]],
    ) -> None:
        self.event(
            "summarizer_filter_results",
            dropped_npc_observations=dropped_npc_observations,
            dropped_supersedes_ids=dropped_supersedes_ids,
        )

    def summarizer_writes(
        self,
        *,
        episodic_written: list[dict[str, Any]],
        semantic_written: list[dict[str, Any]],
        character_written: list[dict[str, Any]],
    ) -> None:
        self.event(
            "summarizer_writes",
            episodic_written=episodic_written,
            semantic_written=semantic_written,
            character_written=character_written,
        )

    def turn_end(
        self,
        *,
        final_status: str,
        dm_attempts: int,
        npc_turns_count: int,
        total_duration_ms: int,
    ) -> None:
        """Emit the final `turn_end` event. `final_status` is one of
        "passed" | "exhausted" | "crashed"."""
        self.event(
            "turn_end",
            final_status=final_status,
            dm_attempts=dm_attempts,
            npc_turns_count=npc_turns_count,
            total_duration_ms=total_duration_ms,
        )

    def error(
        self,
        *,
        source: str,
        message: str,
        traceback: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Emit an `error` event with an optional traceback."""
        self.event(
            "error",
            source=source,
            message=message,
            traceback=traceback,
            payload=payload or {},
        )

    def warning(
        self,
        *,
        source: str,
        message: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Emit a `warning` event."""
        self.event("warning", source=source, message=message, payload=payload or {})

    # --- Lifecycle -----------------------------------------------------

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError as exc:
                _log.warning("tracing: failed to close trace file: %s", exc)
            finally:
                self._file = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def memory_citation_payload(c: Any) -> dict[str, Any]:
    """Convert a `MemoryCitation` to a plain dict for trace payloads.

    Duck-typed (accepts any object with the MemoryCitation attributes) so
    this module does not import from `memory.query` and avoids a circular
    dependency with the orchestrator layer.
    """
    return {
        "chroma_id": c.chroma_id,
        "text": c.text,
        "memory_type": c.memory_type,
        "scene_id": c.scene_id,
        "turn_id_first": c.turn_id_first,
        "turn_id_last": c.turn_id_last,
        "subject": c.subject,
        "created_at_iso": c.created_at_iso,
        "score": c.score,
    }


def citation_payload(c: Any) -> dict[str, Any]:
    """Convert a RAG `Citation` to a plain dict for trace payloads.

    Duck-typed -- see `memory_citation_payload` for the same rationale.
    """
    return {
        "text": c.text,
        "book": c.book,
        "page": c.page,
        "section": c.section,
        "chunk_type": c.chunk_type,
        "score": c.score,
    }


def null_trace_writer() -> TraceWriter:
    """Return a disabled TraceWriter. Use at call sites that want an always-
    callable trace object without branching on None.

    Cheap to construct -- disabled mode opens no files and writes no header.
    """
    return TraceWriter(
        path=None,
        turn_id=0,
        scene_id=0,
        session_id=0,
        campaign_slug="",
        player_input=None,
        scene_description="",
    )


def iter_trace_events(path: Path):
    """Yield parsed events from a turn's JSONL trace file.

    Tolerates an unterminated final line (a crash-mid-event leaves one
    incomplete line; we skip it rather than crashing the reader). Malformed
    lines (invalid JSON) are also skipped with a warning.
    """
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                _log.warning(
                    "tracing: skipping malformed event at %s:%d: %s",
                    path,
                    lineno,
                    exc,
                )
