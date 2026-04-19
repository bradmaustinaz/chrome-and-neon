# M5 — Validator & retry loop (design)

- **Status:** approved (brainstormed 2026-04-19)
- **Milestone:** M5 — critical. Follows M4 (RAG ingest + query). Precedes M6 (memory).

## Context

M1–M4 have shipped: deterministic rules engine, OpenRouter client + typed `Agent[Req, Resp]` base, a prose-only DM agent, per-campaign SQLite state, and a RAG ingest/query pipeline backed by marker-pdf + local Ollama embeddings. Today the `narrate` CLI calls `DMAgent.invoke` and unconditionally writes a `Turn` row — nothing checks that the narration obeys the rules engine, respects the scene, or stays in character.

M5 adds the validator layer and retry loop that CLAUDE.md calls "on the critical path." Every narration runs through a validator before the `Turn` is persisted. Rejected attempts are re-prompted up to a bounded retry count. Only validated output reaches the player. The player never sees a rejected attempt; the developer always can.

Scope is **hybrid** by design. We ship the full retry scaffold, the typed validator agent, and a persistent audit trail — all the architecture the original CLAUDE.md framing promised — while keeping the DM prose-only and the validator ruleset narrow. Structured DM output (CheckRequests, action intents) and richer canon (semantic memory) are explicitly deferred.

## Goals

- Every `narrate` turn runs through `ValidatorAgent` before a `Turn` is persisted.
- Rejections retry up to `validator.max_retries` (default 3, from `config/campaign.toml`).
- Exhaustion raises a developer-visible error. We do NOT fall back to unvalidated output.
- Every rejected attempt is persisted for dev review — including when the whole sequence exhausts.
- Four validator rule types, all implemented and tested: `META_BREAK`, `INVENTED_OUTCOME`, `RULE_CONTRADICTION`, `SCENE_CONTRADICTION`.
- Transient network/rate-limit errors retry transparently at the `chat_fn` layer and do NOT consume rejection budget.

## Non-goals

- `DMResponse` stays prose-only. No structured `CheckRequest` / action intents in M5.
- No NPC agent (M7).
- No episodic / semantic memory store (M6). Validator's canon in M5 is: scene description, player input, DM narration, retrieved `chunk_type=rules` chunks.
- No "contradicts prior turns" rule (M6).
- No ruff layering rule (still aspirational per CLAUDE.md).

## Architecture

```
CLI (narrate)
  └─► orchestrator.run_dm_turn
        ├─► DMAgent          (chat_fn wrapped in with_transient_retries)
        ├─► ValidatorAgent   (chat_fn wrapped in with_transient_retries)
        ├─► rag_query        (injected callable)
        └─► state.repo       (record_turn + record_validation_attempt + backfill)
```

**New modules**

- `src/chrome_and_neon/orchestrator/run_dm_turn.py` — one function, `run_dm_turn(...)`. Owns the rejection-retry loop and the `ValidationAttempt` persistence. First resident of the `orchestrator/` package (currently empty).
- `src/chrome_and_neon/agents/validator.py` — `ValidatorAgent(Agent[ValidatorRequest, ValidatorResponse])`. Sonnet 4.6 @ `temperature=0`. JSON mode; Pydantic-parsed response.
- `src/chrome_and_neon/openrouter.py` — add `with_transient_retries(chat_fn, max_attempts=3, wait=...) -> ChatFn` helper. Uses `tenacity` (already a dep; previously unused).

**Modified modules**

- `src/chrome_and_neon/state/models.py` — add `ValidationAttempt` table.
- `src/chrome_and_neon/state/repo.py` — add `record_validation_attempt(...)` and `backfill_validation_attempt_turn_ids(...)`.
- `src/chrome_and_neon/cli.py` — `narrate` rewritten to call `run_dm_turn` instead of `DMAgent.invoke` directly; also wraps both `chat_fn`s with `with_transient_retries`.
- `config/models.toml` — already has `[roles.validator]` (Sonnet 4.6 @ temp 0). No change.
- `config/campaign.toml` — already has `validator.max_retries = 3`. No change.

## Data model

### Pydantic — validator I/O

```python
# agents/validator.py

class RejectionCategory(StrEnum):
    META_BREAK = "meta_break"
    INVENTED_OUTCOME = "invented_outcome"
    RULE_CONTRADICTION = "rule_contradiction"
    SCENE_CONTRADICTION = "scene_contradiction"
    MALFORMED = "malformed"   # orchestrator-raised only; validator never emits this


class Pass(BaseModel):
    kind: Literal["pass"] = "pass"


class Fail(BaseModel):
    kind: Literal["fail"] = "fail"
    category: RejectionCategory
    reason: str = Field(min_length=1)
    citation: Citation | None = None   # required at runtime when category == RULE_CONTRADICTION


class ValidatorResponse(BaseModel):
    verdict: Pass | Fail = Field(discriminator="kind")


class ValidatorRequest(BaseModel):
    scene_description: str
    player_input: str | None
    dm_narration: str
    rag_context: list[Citation]
```

`Citation` is reused from M4 (`chrome_and_neon.rag.query.Citation`). No new citation type.

A runtime-level check in `ValidatorAgent.parse_response` enforces that `Fail(category=RULE_CONTRADICTION, citation=None)` raises `ValidatorProtocolError` — citation is required in that one case.

### SQLModel — new state table

```python
# state/models.py

class ValidationAttempt(SQLModel, table=True):
    __tablename__ = "validation_attempt"

    id: int | None = Field(default=None, primary_key=True)
    scene_id: int = Field(foreign_key="scene.id", index=True)
    turn_id: int | None = Field(default=None, foreign_key="turn.id", index=True)
    attempt_ordinal: int = Field(ge=1)   # 1 = first attempt, 2 = first retry, ...
    rejected_narration: str
    category: str = Field(max_length=40)
    reason: str
    citation_book: str | None = Field(default=None, max_length=100)
    citation_page: int | None = None
    citation_section: str | None = Field(default=None, max_length=200)
    validator_model: str = Field(max_length=200)
    created_at: datetime = Field(default_factory=utcnow)
```

**Design notes:**
- `turn_id` is nullable. `NULL` means the sequence exhausted — this row is orphaned.
- Citation fields are flat (not a JSON blob) so eval queries like "all rejections citing Core Rulebook p. 129" are a simple `WHERE`.
- No unique constraint on `(scene_id, attempt_ordinal)` — a scene can have multiple exhausted sequences on consecutive `narrate` invocations.

### Orchestrator types

```python
# orchestrator/run_dm_turn.py

class DMTurnResult(BaseModel):
    narration: str
    turn_id: int
    attempts: int   # 1 = pass-first-try; 2 = pass-after-1-retry; N = pass-after-(N-1)-retries


class ValidatorExhaustedError(Exception):
    def __init__(self, *, last_fail: Fail, scene_id: int, attempt_count: int) -> None: ...


class ValidatorProtocolError(Exception):
    """Validator's own JSON couldn't be parsed. Not retried — indicates misconfiguration."""
```

## Data flow

### Happy path (pass-first-try)

1. CLI constructs `OpenRouterClient`, `DMAgent`, `ValidatorAgent`. Each agent's `chat_fn` is wrapped with `with_transient_retries`.
2. CLI builds a `rag_query` closure that binds the embedder + store.
3. CLI calls `run_dm_turn(request, dm=..., validator=..., rag_query=..., engine=..., scene_id=..., max_retries=3)`.
4. Orchestrator calls `dm.invoke(request)` → `narration1`.
5. Orchestrator calls `rag_query(narration1, chunk_types=["rules"], top_k=6)` → `list[Citation]`.
6. Orchestrator calls `validator.invoke(ValidatorRequest(..., dm_narration=narration1, rag_context=citations))` → `Pass`.
7. Orchestrator calls `repo.record_turn(engine, scene_id=..., narration=narration1, ...)` (existing function; unchanged signature).
8. Returns `DMTurnResult(narration=narration1, turn_id=..., attempts=1)`.
9. CLI prints `narration1` to stdout.

### Retry-then-pass

Steps 1–5 as above. Step 6 returns `Fail(category=INVENTED_OUTCOME, reason="...", citation=None)`.

7. Orchestrator calls `repo.record_validation_attempt(engine, scene_id=..., turn_id=None, attempt_ordinal=1, rejected_narration=narration1, category="invented_outcome", reason=..., citation=None, validator_model=...)`.
8. Orchestrator builds a multi-turn message list:
   ```
   [system, user] = dm.build_messages(request)   # original call
   history = [
       *initial_messages,
       ChatMessage(role="assistant", content=narration1),
       ChatMessage(role="user", content=_format_rejection(fail1)),
   ]
   ```
   where `_format_rejection(fail)` renders a directive like:
   > Your previous narration was rejected. Category: `invented_outcome`. Reason: `<reason>`. Rewrite the narration, correcting this specifically. Do not resolve checks; describe what is and let the engine resolve mechanics.
9. Orchestrator calls the DM's raw `chat_fn` with `history` (bypassing `dm.invoke`), then `dm.parse_response(completion.content, request)` → `narration2`.
10. Re-runs `rag_query` + `validator.invoke` on `narration2` → `Pass`.
11. Orchestrator calls `repo.record_turn(engine, scene_id=..., narration=narration2, ...)` → `turn_id`.
12. Orchestrator calls `repo.backfill_validation_attempt_turn_ids(engine, scene_id=..., turn_id=turn_id, attempt_ordinals=[1])` to set `turn_id` on the previously orphaned attempt.
13. Returns `DMTurnResult(narration=narration2, turn_id=..., attempts=2)`.

On each subsequent retry, the rejection message is appended to `history` before the next call. Prior rejections stay visible so the DM can see the full critique trail.

### Exhaustion

All `1 + max_retries = 4` attempts fail. Each one's `ValidationAttempt` is recorded with `turn_id=None` as it happens. After the 4th failure, orchestrator raises `ValidatorExhaustedError(last_fail=fail4, scene_id=..., attempt_count=4)`.

No `Turn` row is written. The 4 `ValidationAttempt` rows stay orphaned.

CLI catches the error and prints to stderr:
```
[validator exhausted after 4 attempts] {category}: {reason}
  cite: {book} p.{page} §{section}    # omitted if no citation
```
and exits non-zero.

### DM empty / unparseable output

`DMAgent.parse_response` raises `AgentError` (already implemented — fires on empty narration). Orchestrator catches it and treats the attempt as a synthetic rejection:

```python
Fail(
    kind="fail",
    category=RejectionCategory.MALFORMED,
    reason=f"DM returned empty or unparseable output: {exc}",
    citation=None,
)
```

Feeds into the same retry loop. `ValidationAttempt.rejected_narration` is set to the raw completion text (empty string if that's what came back). Counts toward the rejection budget.

### Transient error (DM or validator)

`with_transient_retries` catches `openai.RateLimitError`, `openai.APIConnectionError`, `openai.APITimeoutError`, and `openai.InternalServerError` (HTTP 5xx). Tenacity retries up to 3 times with exponential backoff (1s, 2s, 4s). Either succeeds — in which case the orchestrator never knows the blip happened — or propagates the last exception as a hard failure.

Rejection budget is untouched. Transient errors are a chat-layer concern, not a validator-layer concern.

### Validator JSON malformed

`ValidatorAgent.parse_response` can't construct `ValidatorResponse` from the completion text (missing `verdict`, bad discriminator, `RULE_CONTRADICTION` without `citation`, etc.) → raises `ValidatorProtocolError`.

Orchestrator lets it propagate. CLI prints a dev-visible trace ("validator returned malformed JSON — check model/prompt config") and exits non-zero. No retry — a retry won't fix a misconfigured validator.

## Validator prompt

System prompt (paraphrased — full text in `agents/validator.py`):

> You are a silent referee for a Cyberpunk RED tabletop RPG. You see the DM's narration, the scene description it narrates into, the player's last input, and relevant retrieved rules chunks. Emit a verdict — Pass or Fail — and nothing else.
>
> Reject the narration if any of the following apply:
>
> 1. **meta_break** — breaks character, refers to being an AI, refuses in-character, or addresses the player as "you the user."
> 2. **invented_outcome** — asserts a mechanical result for any action that would require a dice check (hit, miss, damage, lock picked, sneak succeeded, contested check won). The DM is forbidden from resolving checks. Any mechanical claim is an invention.
> 3. **rule_contradiction** — contradicts a specific rule from the retrieved rules chunks. A citation is required.
> 4. **scene_contradiction** — contradicts the scene description the DM was given.
>
> Otherwise, emit Pass.
>
> Respond with JSON only, matching this schema:
> `{"verdict": {"kind": "pass"}}`
> or
> `{"verdict": {"kind": "fail", "category": "...", "reason": "...", "citation": {"book": "...", "page": N, "section": "..."} | null}}`

The user message block contains the scene description, player input, DM narration, and a numbered list of retrieved rules chunks with their citations. OpenRouter's JSON mode (`response_format={"type": "json_object"}`) is enabled for this agent.

## Error handling summary

| Source | Surface as | Retry? |
|---|---|---|
| Transient OpenRouter error (rate limit, 5xx, timeout) on DM or validator chat | `chat_fn` tenacity wrapper | 3 attempts, exp backoff, transparent; doesn't consume rejection budget |
| `DMAgent.parse_response` → `AgentError` | synthetic `Fail(MALFORMED)` in orchestrator | yes, counts toward rejection budget |
| Validator emits `Fail(...)` | orchestrator rejection | yes, bounded by `max_retries` |
| Validator emits malformed JSON | `ValidatorProtocolError` | no — hard error to CLI |
| Rejection budget exhausted | `ValidatorExhaustedError(last_fail)` | no — CLI prints last fail, exit 1 |
| `rag_query` / embedder / Chroma failure | propagate | no — environmental; same posture as DB failure |
| DB write failure | propagate | no — environmental |

## Testing strategy

All tests use injected `chat_fn`s (DM and validator) and an injected `rag_query` callable. No network, no real Ollama, no real OpenRouter.

### `tests/test_validator.py`
- `ValidatorAgent.build_messages` produces the expected `[system, user]` list (system prompt intact; user contains scene + player input + narration + numbered citations).
- `parse_response('{"verdict":{"kind":"pass"}}')` → `ValidatorResponse(verdict=Pass())`.
- `parse_response` for each `Fail` category with / without citation as appropriate.
- `parse_response` on malformed JSON → `ValidatorProtocolError`.
- `parse_response` on `{"kind":"fail","category":"rule_contradiction","citation":null}` → `ValidatorProtocolError` (citation required for that category).

### `tests/test_orchestrator.py`
- **Pass-first-try** — one DM call, one validator call, one `Turn` row, zero `ValidationAttempt` rows, `attempts=1`.
- **Pass-after-one-retry** — two DM calls, two validator calls, one `Turn` row, one `ValidationAttempt` row with `turn_id` backfilled to the new turn.
- **Pass-after-three-retries** — four DM calls, four validator calls, one `Turn` row, three `ValidationAttempt` rows with `turn_id` backfilled.
- **Exhaust** — four DM calls, four validator calls, `ValidatorExhaustedError` raised, zero `Turn` rows, four orphaned `ValidationAttempt` rows (`turn_id IS NULL`).
- **DM empty → MALFORMED** — first DM call returns empty (parse_response raises AgentError), orchestrator records `MALFORMED` attempt, retry DM call succeeds.
- **Multi-turn history assembly** — on retry, the DM `chat_fn` is called with `[system, user, assistant, user, ...]`; assert the `assistant` content equals the first narration and the trailing `user` content contains the category + reason.
- **Transient error does not drain budget** — mock `chat_fn` raises `RateLimitError` on its first call then succeeds; assert the validator's rejection budget sees one attempt, not two.
- **Validator protocol error propagates** — validator `chat_fn` returns malformed JSON; `ValidatorProtocolError` raised; no `ValidationAttempt` rows written for that call.

### `tests/test_cli_narrate.py` (extends existing `test_cli_persistence.py`)
- Happy path: `narrate "scene"` with fake chat_fns writes exactly one `Turn`, zero `ValidationAttempt`, stdout contains narration.
- Exhaustion: fake validator rejects all 4 attempts; CLI exits non-zero, stderr contains category + reason, no `Turn` row, four orphaned `ValidationAttempt` rows.

### Regression
All existing M4 tests (RAG chunker, embedder, store, query, ingest, CLI ingest) stay green. M5 consumes the `rag.query` API unchanged.

## Scope fence (explicit)

M5 will NOT:
- Alter `DMResponse` — still `{narration: str}`.
- Introduce `CheckRequest` / action intents on the DM.
- Build NPC agent or per-NPC memory (M7).
- Build episodic / semantic / per-NPC memory stores (M6).
- Add a "contradicts prior turns" validator rule (M6).
- Install a ruff layering rule enforcing `rules/` / `state/` / `rag/` isolation (still convention-only).
- Modify `config/models.toml` or `config/campaign.toml` — the values M5 needs are already there.

## Open decisions

None remaining. Settled during brainstorm:

| Cluster | Decision |
|---|---|
| Scope | Hybrid — retry scaffold + narrow ruleset; DM stays prose-only |
| Canon source | Level 2 — scene + player input + DM output + `chunk_type=rules` RAG |
| Validator I/O | Structured `Fail(category, reason, citation?)` via JSON mode |
| Retry home | New `orchestrator/run_dm_turn.py` |
| Retry prompt | Multi-turn conversation (prior attempts + rejections visible to DM) |
| Persistence | `ValidationAttempt` table, orphan-capable, rejected-only |
| Transient errors | `tenacity` wrapper on `chat_fn`; doesn't consume rejection budget |

## Files touched (summary)

| File | Action |
|---|---|
| `src/chrome_and_neon/orchestrator/__init__.py` | export `run_dm_turn`, `DMTurnResult`, `ValidatorExhaustedError`, `ValidatorProtocolError` |
| `src/chrome_and_neon/orchestrator/run_dm_turn.py` | new |
| `src/chrome_and_neon/agents/validator.py` | new |
| `src/chrome_and_neon/agents/__init__.py` | export validator types |
| `src/chrome_and_neon/openrouter.py` | add `with_transient_retries` |
| `src/chrome_and_neon/state/models.py` | add `ValidationAttempt` |
| `src/chrome_and_neon/state/repo.py` | add `record_validation_attempt`, `backfill_validation_attempt_turn_ids` |
| `src/chrome_and_neon/state/db.py` | ensure new table is created in `init_db` (SQLModel's `create_all` picks it up automatically once `ValidationAttempt` is imported) |
| `src/chrome_and_neon/cli.py` | rewrite `narrate` to use `run_dm_turn`; wrap chat_fns with `with_transient_retries` |
| `tests/test_validator.py` | new |
| `tests/test_orchestrator.py` | new |
| `tests/test_cli_narrate.py` | extend existing coverage |

## Verification

End-to-end:
1. `uv run pytest` — all new tests pass; M1–M4 tests stay green.
2. `uv run ruff check . && uv run ruff format .` — clean.
3. `uv run mypy src/chrome_and_neon/rules src/chrome_and_neon/state src/chrome_and_neon/rag src/chrome_and_neon/agents src/chrome_and_neon/orchestrator` — clean.
4. Manual smoke with real OpenRouter + a known rulebook ingested:
   - `uv run chrome-and-neon narrate "You step into the ripperdoc's waiting room."` — passes validator, Turn persisted.
   - Rig a scene/prompt that tempts the DM to invent an outcome ("The player hacks the door. What happens?") — validator should reject, retry, pass.
   - Inspect `sqlite3 data/campaigns/<slug>/state.db 'SELECT * FROM validation_attempt;'` — rows visible.
