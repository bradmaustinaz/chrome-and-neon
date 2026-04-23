# Tracing & logging

Chrome & Neon captures two independent observability streams:

- **Per-turn traces** — one JSONL file per DM turn under
  `data/campaigns/<slug>/traces/turn_<id>.jsonl`. Full debug reconstruction:
  every LLM call (prompt + raw completion), every memory/RAG query and its
  results, every validator verdict with its CoT reasoning, every state
  mutation. Written by [`chrome_and_neon.tracing.TraceWriter`](../src/chrome_and_neon/tracing.py).
- **Process logs** — a rotating JSON-line log at `data/logs/chrome_neon.log`.
  Scannable event stream for errors, warnings, and milestone events across
  a whole CLI process. Configured by [`chrome_and_neon.logging_setup.setup_logging`](../src/chrome_and_neon/logging_setup.py).

Both ship in M7.5 N, after the validator reasoning-discipline fix surfaced
that the codebase had zero application logging and the DB preserved only
outcomes (narration text, rejection category), not the context that led
there.

---

## When to use which

| Question | Tool |
|---|---|
| Why did turn 42 fail the validator on attempt 3? | **Trace** — read `turn_42.jsonl`, filter `validator_verdict` events |
| What did the DM actually see as ESTABLISHED CANON last Thursday? | **Trace** — `dm_request_built` event |
| Did this scenario trigger summarizer? Which facts got written? | **Trace** — `summarizer_threshold_check` + `summarizer_writes` events |
| Is my process crashing on a specific kind of error? | **Log** — `tail -f data/logs/chrome_neon.log` |
| Which scenarios in a matrix had validator rejections? | **DB** — query `ValidationAttempt`; drill into individual traces for detail |
| Did a drift fix actually change behavior? | Replay against captured traces (future work), or diff ValidationAttempt rows |

---

## Environment variables

| Env var | Default | Effect |
|---|---|---|
| `chrome_neon_log_level` | `INFO` | Root logger level. Set to `DEBUG` for verbose logs; `WARNING`+ to cut noise. |
| `chrome_neon_trace_enabled` | `true` | When `false`, `TraceWriter` runs in disabled mode — no files created, no disk writes. Every method is a cheap pass-through. |
| `CHROME_NEON_DATA_DIR` | `./data` | Where traces/logs/campaigns live. Tracing respects this. |

Disabled mode exists so unit tests and performance-sensitive paths can
opt out without branching at every call site.

---

## Invariants

1. **Append-only.** Events are written in call order. Readers reconstruct
   the timeline by reading top-to-bottom. Never rewrite a line once
   written.
2. **Flush-per-event.** Every event write is followed by `flush()`. A
   crashed turn leaves a valid prefix of its trace on disk — that is the
   whole point of having traces.
3. **Best-effort.** A serialization failure (unpicklable object in a
   payload, OS write error) logs a warning but does NOT raise and does
   NOT corrupt the file. Subsequent events keep writing.
4. **Additive-only schema evolution.** New event kinds may be added at
   any time. Existing kinds never remove or rename a field — readers
   tolerate extra fields via `extra: allow` on payloads. Adding a new
   field to an existing kind is fine; older traces simply won't have it.
5. **Disabled mode is a full no-op.** `path=None` creates no directory,
   no file, writes nothing. Every method returns immediately. Call sites
   can use the same `TraceWriter` object unconditionally.
6. **`kind` is a string, not an enum.** Future milestones add new kinds
   without touching a central registry. Stability is enforced by
   documentation (this file) and by the helper methods on `TraceWriter`.

---

## File layout

```
data/
  logs/
    chrome_neon.log          # rotating JSON log, 10 MB per file, 5 backups
    chrome_neon.log.1
    ...
  campaigns/
    <slug>/
      state.db
      chroma/
      traces/
        turn_1.jsonl          # header + events for DM turn 1
        turn_2.jsonl          # turn 2 (may include NPC turns 2a/2b in-band)
        ...
        index.jsonl           # (planned) one-line summaries for fast scan
```

**Per-turn file includes NPC fan-outs.** When a DM turn delegates to Rex
and Maya, all three turns' events (the DM turn, Rex's NPC turn, Maya's
NPC turn) land in the same `turn_<DM_id>.jsonl`. NPC-turn events are
distinguished by the `role` / `speaker_npc_slug` fields on the individual
events. This keeps the full narrative beat in one file.

**Scene-end summarizer** events also land in the triggering DM turn's
trace file — same reasoning.

---

## Event taxonomy

Every event carries three invariant fields:

- `ts` — ISO8601 wall-clock timestamp (UTC).
- `elapsed_ms` — milliseconds since `TraceWriter` construction
  (monotonic; non-decreasing across events in a single turn).
- `kind` — string identifying the event type.

Kind-specific payload fields follow. The table below is exhaustive for
M7.5 N; M8+ will add more (netrun, Role abilities).

### Lifecycle

| kind | When emitted | Key payload |
|---|---|---|
| `turn_start` | First event on construction | `turn_id`, `scene_id`, `session_id`, `campaign_slug`, `player_input`, `scene_description`, `git_commit`, `git_branch`, `git_dirty`, `python_version`, `platform`, `chrome_and_neon_version`, `config_snapshot`, `seeded_npcs_db` |
| `turn_end` | Last event before `close()` | `final_status` ("passed" \| "exhausted" \| "crashed"), `dm_attempts`, `npc_turns_count`, `total_duration_ms` |

### Memory queries

| kind | When emitted | Key payload |
|---|---|---|
| `memory_query` | Before a memory.query / query_by_subjects / character.query call | `source` (e.g. `"dm_turn_seed"`, `"validator_canon"`, `"npc_own_memory"`, `"summarizer_candidates"`, `"query_by_subjects"`), `memory_type` ("episodic" \| "semantic" \| "character"), `query_text` (for similarity) OR `subjects` (for metadata), `npc_id`, `observation_kind`, `top_k` |
| `memory_query_result` | After the query returns | `results: [{chroma_id, text, subject, memory_type, scene_id, turn_id_first, turn_id_last, created_at_iso, score}]`, `latency_ms` |

### RAG queries

| kind | When emitted | Key payload |
|---|---|---|
| `rag_query` | Before a RAG retrieval | `source` (e.g. `"dm_flavor"`, `"validator_rules"`, `"npc_dossier"`, `"npc_lore"`), `text`, `chunk_types`, `top_k`, `embedder_model`, `embedder_dim` |
| `rag_query_result` | After retrieval | `results: [{chunk_id, text, book, page, section, chunk_type, score}]`, `latency_ms` |

### LLM calls

| kind | When emitted | Key payload |
|---|---|---|
| `llm_call` | Immediately before `chat_fn(...)` | `role` ("dm" \| "validator" \| "npc" \| "summarizer" \| "dossier_extractor"), `model`, `temperature`, `max_tokens`, `response_format`, `messages` (full list of {role, content}), `attempt_ordinal` (nullable; set for validator/DM retries), `speaker_npc_slug`, `prompt_char_len` |
| `llm_response` | Immediately after `chat_fn(...)` returns | `role`, `raw_content` (bytes as returned), `stripped_content` (after `strip_json_fences`), `prompt_tokens`, `completion_tokens`, `finish_reason`, `latency_ms`, `attempt_ordinal`, `speaker_npc_slug` |
| `parse_result` | After `parse_response()` | `role`, `status` ("success" \| "error"), `parsed` (on success), `error_type`, `error_message` |

### Validator

| kind | When emitted | Key payload |
|---|---|---|
| `validator_verdict` | After `parse_response` succeeds on a validator call | `attempt_ordinal`, `speaker_mode` ("dm" \| "npc" \| future), `speaker_npc_slug`, `verdict` ("pass" \| "fail"), `category`, `reason`, `citation`, `reasoning` (the N1 CoT field), `matched_drift_phrase` (non-null when `_SELF_CONTRADICTS_FAIL_RE` caught a self-contradiction) |

### DM delegation

| kind | When emitted | Key payload |
|---|---|---|
| `delegation_slug_check` | After DM parse success, before NPC fan-out | `slugs_emitted`, `seeded_slugs`, `unknown_slugs` (non-empty → MALFORMED retry) |

### NPC turns

| kind | When emitted | Key payload |
|---|---|---|
| `npc_turn_start` | At the start of each `run_npc_turn` | `npc_slug`, `npc_id` (DB), `delegation_context` |
| `npc_final` | At the end of each NPC turn (success path only) | `npc_slug`, `turn_id`, `total_attempts`, `self_observation`, `character_memory_write` |

### Summarizer

| kind | When emitted | Key payload |
|---|---|---|
| `summarizer_threshold_check` | Every DM turn at scene-end | `unsummarized_token_sum`, `threshold`, `triggered` |
| `summarizer_filter_results` | After summarizer response, before writer | `dropped_npc_observations`, `dropped_supersedes_ids` |
| `summarizer_writes` | After the writer returns | `episodic_written`, `semantic_written`, `character_written` |

### State mutations

| kind | When emitted | Key payload |
|---|---|---|
| `state_write` | After any state/DB row insert or update | `table`, `op` ("insert" \| "update"), `row` |

### Errors & warnings

| kind | When emitted | Key payload |
|---|---|---|
| `error` | Any caught exception that changes control flow | `source`, `message`, `traceback`, `payload` |
| `warning` | Non-fatal anomaly worth recording | `source`, `message`, `payload` |

---

## How to add a new event kind

1. **Pick a stable `kind` string.** Namespace it by domain: `netrun_round_start`, `role_ability_triggered`, etc. Never reuse a retired kind name with different semantics.
2. **Add a typed helper method to `TraceWriter`.** Mirror the pattern of existing methods — all keyword-only, explicit about the payload fields. Example:

   ```python
   def netrun_round_start(
       self,
       *,
       round_ordinal: int,
       arch_id: int,
       program_memory: dict[str, int],
   ) -> None:
       """Emit a netrun_round_start event at the top of each netrun round."""
       self.event(
           "netrun_round_start",
           round_ordinal=round_ordinal,
           arch_id=arch_id,
           program_memory=program_memory,
       )
   ```
3. **Call it from the orchestrator / agent site** where the event logically occurs. If the writer is `None` (disabled mode), the call is a no-op — but prefer passing the real writer everywhere so traces stay complete.
4. **Document the new kind in this file** under the appropriate section. Include: when it's emitted, its key payload fields, and what failure mode it helps diagnose.
5. **Commit the helper + the wiring + the doc in the same commit.** If you add a new kind without documenting it, the commit is incomplete.

---

## How to add tracing to a new agent

Pattern, in order of change:

1. **Pass the writer down.** The orchestrator owns the `TraceWriter` for a turn. New agents receive it through the call chain:

   ```python
   def run_my_agent_turn(
       ...,
       trace: TraceWriter | None = None,
   ) -> MyResult: ...
   ```

   `None` default means tests and legacy call sites keep working.
2. **Emit `*_request_built`** — capture the full `MyRequest.model_dump()` plus any derivation context (memory citations, RAG chunks).
3. **Wrap the `chat_fn` call** so both `llm_call` and `llm_response` are emitted around it. Track `attempt_ordinal` for retry loops.
4. **Emit `parse_result`** after `agent.parse_response(...)` returns or raises.
5. **If the agent is validator-gated, emit `validator_verdict`** at the point the orchestrator consumes the verdict.
6. **Emit `state_write`** after any DB insert/update this agent triggers.
7. **Emit domain-specific events** (e.g. `netrun_round_start`) at natural boundaries.
8. **Add tests** that assert the events land in the trace file. The pattern is:

   ```python
   def test_my_agent_emits_events(tmp_path):
       trace_path = tmp_path / "turn_1.jsonl"
       writer = TraceWriter(path=trace_path, turn_id=1, ...)
       run_my_agent_turn(..., trace=writer)
       writer.close()
       kinds = [e["kind"] for e in iter_trace_events(trace_path)]
       assert "my_request_built" in kinds
       assert "llm_call" in kinds
       assert "parse_result" in kinds
   ```

---

## Reading traces

Quick triage:

```bash
# Count events by kind
jq -r '.kind' data/campaigns/<slug>/traces/turn_<id>.jsonl | sort | uniq -c

# Show validator verdicts with reasoning
jq 'select(.kind == "validator_verdict") | {attempt_ordinal, verdict, reasoning}' \
   data/campaigns/<slug>/traces/turn_<id>.jsonl

# Show the raw DM completion for a drifted turn
jq 'select(.kind == "llm_response" and .role == "dm") | .raw_content' \
   data/campaigns/<slug>/traces/turn_<id>.jsonl

# Which canon was in context?
jq 'select(.kind == "dm_request_built") | .dm_request.memory_context' \
   data/campaigns/<slug>/traces/turn_<id>.jsonl
```

The [`iter_trace_events`](../src/chrome_and_neon/tracing.py) helper in
`chrome_and_neon.tracing` yields parsed events and tolerates a crash-mid-
turn (unterminated final line is skipped, not a parse error).

---

## Replay (shipped M7.5 N+)

`scripts/replay_trace.py` reads a `turn_<id>.jsonl` and offers two modes:

- `summarize` — pure parser: renders a chronological timeline of every
  LLM call, verdict, state mutation, and summarizer event with
  `elapsed_ms` prefixes, plus an aggregate event-kind counter and the
  final DM narration + NPC lines. No API calls, no engine setup — use
  it to investigate any captured turn cold.
- `replay` — re-runs the turn against a scripted `chat_fn` that plays
  back the captured raw completions in order, then compares the re-run's
  final narration + attempt count + NPC turn count against what the
  trace recorded; non-zero exit on divergence. Routes LLM calls by
  system-prompt content (same heuristic the brute-force harness uses).
  Memory + RAG queries fall through to the live store, so drift in
  external state between capture and replay surfaces as divergence —
  in scope for regression testing (fix changes logic + prompt, live
  state stays the same).

Use cases:

- Fix a prompt → rerun against a broken turn → confirm no rejection.
- Introduce a new validator category → check it doesn't false-trigger on
  past clean turns.
- Benchmark alternative models against the same canned inputs.

The trace format is replay-ready by design: every `llm_call` +
`llm_response` pair captures what the API saw and returned, and memory
/ RAG queries cache their results in the same file.

---

## Privacy

Traces contain the full text of prompts, completions, and retrieved
chunks. This is single-player local data — no sharing risk. If traces
are ever attached to a bug report or shipped off-machine, a redactor
(strip API keys, player real names, etc.) should be added first. Not a
priority for M7.5 N.
