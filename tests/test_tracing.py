"""Tests for chrome_and_neon.tracing.TraceWriter.

The trace writer produces one JSONL file per turn under
`data/campaigns/<slug>/traces/turn_<id>.jsonl`. Each line is a structured
event with `ts`, `elapsed_ms`, `kind`, plus kind-specific payload.

Design requirements under test:
- Append-only JSONL (one event per line).
- Every event carries `ts` (wall-clock ISO8601), `elapsed_ms` (monotonic
  ms since writer creation), and `kind` (string).
- Header event is written on construction and captures immutable turn
  context (turn_id, scene_id, config snapshot, git commit, etc.).
- Best-effort writes: a serialization failure on one event logs a
  warning but does NOT raise or corrupt the file.
- Disabled mode (`path=None`) is a full no-op — no file created, every
  method is a cheap pass-through so call sites can use it
  unconditionally without `if trace: ...` guards.
- Flush after every write so partial crashes leave a valid prefix of
  the trace on disk (debugging tool must work even when the turn itself
  crashed).
"""

from __future__ import annotations

import json
from pathlib import Path

from chrome_and_neon.tracing import TraceWriter, iter_trace_events


def _read_events(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_writer_creates_file_at_path(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=2,
        session_id=3,
        campaign_slug="test",
        player_input=None,
        scene_description="A scene.",
    )
    writer.close()
    assert p.exists()


def test_header_event_is_written_on_construction(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=7,
        scene_id=2,
        session_id=3,
        campaign_slug="neon",
        player_input="I greet the fixer.",
        scene_description="A rainy alley.",
    )
    writer.close()

    events = _read_events(p)
    assert len(events) >= 1
    header = events[0]
    assert header["kind"] == "turn_start"
    assert header["turn_id"] == 7
    assert header["scene_id"] == 2
    assert header["session_id"] == 3
    assert header["campaign_slug"] == "neon"
    assert header["player_input"] == "I greet the fixer."
    assert header["scene_description"] == "A rainy alley."
    # Must record which code version produced the trace so 6-month-old
    # traces are still identifiable. Dirty flag distinguishes clean checkouts.
    assert "git_commit" in header
    assert "git_dirty" in header
    assert isinstance(header["git_dirty"], bool)
    assert "python_version" in header
    assert "chrome_and_neon_version" in header


def test_every_event_has_ts_elapsed_ms_kind(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event("custom_event", foo="bar", count=3)
    writer.close()

    events = _read_events(p)
    for ev in events:
        assert "ts" in ev
        assert "elapsed_ms" in ev
        assert "kind" in ev
        assert isinstance(ev["elapsed_ms"], int)
        assert ev["elapsed_ms"] >= 0


def test_events_appear_in_write_order(tmp_path: Path) -> None:
    """JSONL order == call order. Load-bearing for timeline reconstruction."""
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event("first", n=1)
    writer.event("second", n=2)
    writer.event("third", n=3)
    writer.close()

    events = _read_events(p)
    # turn_start header + 3 user events
    assert [e["kind"] for e in events] == ["turn_start", "first", "second", "third"]
    assert [e.get("n") for e in events if e["kind"] != "turn_start"] == [1, 2, 3]


def test_elapsed_ms_monotonic_across_events(tmp_path: Path) -> None:
    """Sequential events must have non-decreasing elapsed_ms."""
    import time

    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event("a")
    time.sleep(0.001)  # guarantee measurable delta
    writer.event("b")
    writer.close()

    events = _read_events(p)
    elapsed = [e["elapsed_ms"] for e in events]
    assert elapsed == sorted(elapsed), "elapsed_ms must be non-decreasing"


def test_disabled_mode_writes_no_file(tmp_path: Path) -> None:
    """path=None = full no-op. Call sites don't need `if trace: ...` guards."""
    writer = TraceWriter(
        path=None,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    # Every method should be a safe no-op when disabled.
    writer.event("anything", payload={"nested": True})
    writer.memory_query(source="dm_turn_seed", memory_type="semantic", query_text="x", top_k=5)
    writer.close()

    # No file should exist anywhere in tmp_path because path=None.
    assert list(tmp_path.iterdir()) == []


def test_writer_flushes_after_every_event(tmp_path: Path) -> None:
    """Flush-per-event is load-bearing: a crashed turn must still leave a
    readable prefix of its trace on disk."""
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event("before_crash", stage="early")
    # Don't call close() -- simulate a crash mid-turn.
    # The trace must still be readable because of the flush.
    events = _read_events(p)
    assert any(e["kind"] == "before_crash" for e in events)


def test_writer_best_effort_on_unserializable_payload(tmp_path: Path) -> None:
    """Payload with a non-JSON-serializable value must not crash the turn.

    The writer should log a warning and skip the event, OR serialize with
    a fallback (str()). Either way, subsequent events keep working.
    """
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )

    class Unpicklable:
        def __repr__(self) -> str:
            return "<Unpicklable>"

    # Must not raise.
    writer.event("has_unserializable", obj=Unpicklable())
    writer.event("after_unserializable", ok=True)
    writer.close()

    events = _read_events(p)
    # The later event MUST still be written.
    assert any(e["kind"] == "after_unserializable" and e.get("ok") is True for e in events)


def test_writer_as_context_manager(tmp_path: Path) -> None:
    """with-statement opens and closes cleanly."""
    p = tmp_path / "turn_1.jsonl"
    with TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    ) as writer:
        writer.event("inside", ok=True)
    # After the with block, file is closed -- we can read it.
    events = _read_events(p)
    assert any(e["kind"] == "inside" for e in events)


# --- Specific event-kind methods ---------------------------------------


def test_memory_query_method(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.memory_query(
        source="dm_turn_seed",
        memory_type="semantic",
        query_text="rainy alley",
        top_k=5,
    )
    writer.memory_query_result(
        results=[
            {
                "chroma_id": "abc123",
                "text": "The alley behind The Afterlife.",
                "subject": "The Afterlife",
                "memory_type": "semantic",
                "score": 0.92,
            }
        ],
        latency_ms=23,
    )
    writer.close()

    events = _read_events(p)
    query = next(e for e in events if e["kind"] == "memory_query")
    assert query["source"] == "dm_turn_seed"
    assert query["memory_type"] == "semantic"
    assert query["query_text"] == "rainy alley"
    assert query["top_k"] == 5

    result = next(e for e in events if e["kind"] == "memory_query_result")
    assert len(result["results"]) == 1
    assert result["results"][0]["chroma_id"] == "abc123"
    assert result["latency_ms"] == 23


def test_rag_query_method(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.rag_query(
        source="validator_rules",
        text="armor absorbs damage",
        chunk_types=["rules"],
        top_k=3,
        embedder_model="mxbai-embed-large",
    )
    writer.rag_query_result(
        results=[
            {
                "chunk_id": "c1",
                "text": "Armor SP halves damage.",
                "book": "Core",
                "page": 197,
                "section": "SP",
                "chunk_type": "rules",
                "score": 0.88,
            }
        ],
        latency_ms=45,
    )
    writer.close()

    events = _read_events(p)
    assert any(e["kind"] == "rag_query" for e in events)
    assert any(e["kind"] == "rag_query_result" for e in events)


def test_llm_call_and_response_methods(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.llm_call(
        role="dm",
        model="anthropic/claude-opus-4.7",
        temperature=0.8,
        max_tokens=1024,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You are the GM."},
            {"role": "user", "content": "Narrate."},
        ],
    )
    writer.llm_response(
        role="dm",
        raw_content='{"narration": "The alley is dark."}',
        stripped_content='{"narration": "The alley is dark."}',
        prompt_tokens=100,
        completion_tokens=50,
        finish_reason="stop",
        latency_ms=1500,
    )
    writer.close()

    events = _read_events(p)
    call = next(e for e in events if e["kind"] == "llm_call")
    assert call["role"] == "dm"
    assert call["model"] == "anthropic/claude-opus-4.7"
    assert len(call["messages"]) == 2
    resp = next(e for e in events if e["kind"] == "llm_response")
    assert resp["role"] == "dm"
    assert resp["prompt_tokens"] == 100
    assert resp["completion_tokens"] == 50


def test_validator_verdict_method(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.validator_verdict(
        attempt_ordinal=1,
        speaker_mode="dm",
        speaker_npc_slug=None,
        verdict="fail",
        category="canon_contradiction",
        reason="DM said Maya has both arms.",
        citation=None,
        reasoning="DM narrates both arms, canon says left arm lost.",
    )
    writer.close()

    events = _read_events(p)
    v = next(e for e in events if e["kind"] == "validator_verdict")
    assert v["verdict"] == "fail"
    assert v["category"] == "canon_contradiction"
    assert v["reasoning"].startswith("DM narrates")


def test_turn_end_method(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.turn_end(
        final_status="passed",
        dm_attempts=2,
        npc_turns_count=1,
        total_duration_ms=5432,
    )
    writer.close()

    events = _read_events(p)
    end = next(e for e in events if e["kind"] == "turn_end")
    assert end["final_status"] == "passed"
    assert end["dm_attempts"] == 2
    assert end["npc_turns_count"] == 1


# --- Schema evolution guard --------------------------------------------


def test_extra_keyword_args_land_in_payload(tmp_path: Path) -> None:
    """event() must accept arbitrary **payload to support additive schema
    evolution without changing the writer's signature. This is load-bearing
    for M8/M9/M10 adding new event kinds."""
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event(
        "future_m8_event",
        program_name="Sword",
        ice_type="Hellhound",
        arbitrary_nested={"a": [1, 2], "b": "c"},
    )
    writer.close()

    events = _read_events(p)
    ev = next(e for e in events if e["kind"] == "future_m8_event")
    assert ev["program_name"] == "Sword"
    assert ev["ice_type"] == "Hellhound"
    assert ev["arbitrary_nested"] == {"a": [1, 2], "b": "c"}


# --- iter_trace_events helper ------------------------------------------


def test_iter_trace_events_yields_events_in_order(tmp_path: Path) -> None:
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event("a")
    writer.event("b")
    writer.close()

    kinds = [e["kind"] for e in iter_trace_events(p)]
    assert kinds == ["turn_start", "a", "b"]


def test_iter_trace_events_tolerates_unterminated_file(tmp_path: Path) -> None:
    """Simulate a crash-mid-turn: last line not newline-terminated. Reader
    must still yield all complete JSON lines."""
    p = tmp_path / "turn_1.jsonl"
    writer = TraceWriter(
        path=p,
        turn_id=1,
        scene_id=1,
        session_id=1,
        campaign_slug="t",
        player_input=None,
        scene_description="Scene.",
    )
    writer.event("a")
    # Don't close -- file ends without final newline on the last event.
    events = list(iter_trace_events(p))
    # turn_start + a
    assert len(events) >= 2
    assert events[-1]["kind"] == "a"
