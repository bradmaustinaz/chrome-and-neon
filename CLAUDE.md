# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Chrome & Neon is a single-player, text-based Cyberpunk RED TRPG engine. One human plays one PC; a DM agent and per-NPC agents (all running on OpenRouter) voice everything else. Campaigns are structured as **gigs inside a longer arc**. A deterministic rules engine owns all mechanics — agents never decide outcomes, only narrate them.

## Commands

```bash
# Setup
uv sync                                    # install deps
cp .env.example .env                       # add OPENROUTER_API_KEY

# Run
uv run chrome-and-neon                     # launch TUI
uv run chrome-and-neon new-campaign <name>
uv run chrome-and-neon list-campaigns
uv run chrome-and-neon seed-npc <slug> --name "..." --role <role> --pronouns "she/her" --dossier "..."  # auto-extracts dossier canon
uv run chrome-and-neon update-npc <slug> --dossier "..." [--replace-canon]   # re-extract & accrete (or supersede) canon
uv run chrome-and-neon list-npcs [--all]                      # --all includes retired
uv run chrome-and-neon retire-npc <slug>                      # soft-delete (NPC died / left play); canon preserved
uv run chrome-and-neon unretire-npc <slug>                    # reverse (retcon / clone / body-double)
uv run chrome-and-neon narrate "<scene>" --player "<input>"   # one DM turn (+ any NPC lines the DM delegates)
uv run chrome-and-neon end-scene                              # flush-summarize + close scene
uv run chrome-and-neon end-session                            # cascade end-scene, close session

# RAG
uv run chrome-and-neon ingest <pdf> --book "<Label>" --type <chunk_type>  # --replace to force
uv run chrome-and-neon rag-query "<text>" --type rules --type lore --top-k 5

# Develop
uv run pytest                              # full suite
uv run pytest tests/test_combat.py -k crit # single test / pattern
uv run ruff check . && uv run ruff format .
uv run mypy src/chrome_and_neon/rules src/chrome_and_neon/state src/chrome_and_neon/memory src/chrome_and_neon/agents src/chrome_and_neon/orchestrator
```

## Architecture: three layers, one direction

```
TUI (textual)  →  Orchestrator  →  Agents (LLM)  →  OpenRouter
                      ↓                ↓
                  Rules engine    Validator (LLM)
                      ↓                ↓
                  State (SQLite)  RAG (Chroma) + Memory
```

**Rule of thumb:** data flows down-and-right; control flows left-to-right through the orchestrator. The TUI never talks to an agent directly; agents never mutate state directly.

### Deterministic core (`rules/`, `state/`)

Pure Python, zero LLM imports. All Cyberpunk RED mechanics live here:
- `rules/dice.py` — 1d10 with CP RED crit/fumble (natural 10 explodes, natural 1 is a critical failure that requires a second d10 to determine the magnitude).
- `rules/character.py` — stats, skills, HP, seriously-wounded threshold, death save math.
- `rules/combat.py` — rounds, actions, armor SP and ablation, crit injuries table.
- `rules/gear.py` — weapons, armor, cyberware, humanity cost.
- `rules/netrun.py` — **M8.** NET architecture, programs, ICE, per-round actions.
- `rules/roles.py` — **M8.** Role abilities for all 10 Roles.
- `state/` — SQLModel schema + repo + per-campaign engine. One SQLite DB per campaign under `data/campaigns/<slug>/state.db`.

**If a check is needed, the agent requests it; the engine rolls; the engine returns the outcome.** Agents narrate outcomes, never invent them.

### Agent layer (`agents/`, `orchestrator/`)

Every agent is a Pydantic-typed function. Every request and response has a schema — no free-form JSON parsing.

- `agents/base.py` — `Agent[Req, Resp]` generic base: typed build_messages / parse_response / invoke, chat_fn injected for testability. Exposes `strip_json_fences()` for JSON-mode parsers.
- `agents/dm.py` — **shipped M2, extended M6/M7/M7.5.** Narrates scenes, requests checks. Emits a JSON envelope `{narration, delegated_lines[]}`; each delegated line names a seeded NPC slug whose own agent voices the dialog. Receives seeded NPC summaries with pronouns; system prompt forbids inventing details about seeded NPCs.
- `agents/validator.py` — **shipped M5, extended M7/M7.5/M7.5 N.** Checks DM/NPC output against rules engine and canon. Returns `Pass` or `Fail(reason)`; orchestrator re-prompts on fail up to `validator.max_retries` (config/campaign.toml). `speaker_mode` is `"dm"` or `"npc"`; in NPC mode the canon pool additionally includes that NPC's own prior observations. Pronoun mismatches + dossier-fact contradictions are `canon_contradiction`. **The player never sees rejected output.** **N (reasoning discipline):** `ValidatorResponse.reasoning` is emitted BEFORE `verdict` in the schema — ordering is load-bearing, the LLM commits to a verdict only after writing its CoT. Pydantic's `_SELF_CONTRADICTS_FAIL_RE` catches the drift pattern (Fail verdict + reasoning that declares "fully consistent" / "is consistent with all"). Prompt explicitly scopes ground truth: only canon, scene description, rulebook, and in NPC mode the speaking NPC's memory are canonical — **player input is context, not canon**. The DM correctly contradicting a wrong player guess is required behavior, not a violation.
- `agents/npc.py` — **shipped M7, extended M7.5.** Factory `build_npc_agent(npc, chat_fn, role_defaults)` spawns per-NPC instances. Each call receives the DM's narration + delegation context + the NPC's own character memory + pronouns; emits `{dialog, stage_direction?, self_observation?}`.
- `agents/dossier_extractor.py` — **shipped M7.5.** One-shot Sonnet agent called at `seed-npc` time. Emits two buckets: `facts` (identity-level semantic facts → canon, validator-enforced) and `personality_notes` (prose paragraph capturing tone/manner/speech habits → stored on `NPC.personality_notes`, rendered to the DM every turn as guidance, NOT canon-enforced). Identity covers cyberware, gear, physical traits, history, allegiances, pronouns. Personality covers attitudes, speech patterns, mannerisms, typical mood — the things a character can vary without breaking a scene.
- `agents/summarizer.py` — **shipped M6, extended M7.** Post-scene, condenses transcript into episodic + semantic + per-NPC memory. Receives `seeded_npcs[]` so it emits `npc_observations.npc_id` values only from the canonical slug set.
- `orchestrator/run_dm_turn.py` — one DM turn end-to-end: memory query, DM invoke with retry, validator, on pass fan out one `run_npc_turn` per `delegated_line`, then summarizer.
- `orchestrator/run_npc_turn.py` — one NPC-voiced Turn at the DM's delegation; mirrors the DM retry loop; writes optional `self_observation` to character memory.
- `orchestrator/summarize_scene.py` — scene-end summarizer trigger; belts-and-braces filters on hallucinated supersedes_ids and npc_ids.

Model selection per role lives in `config/models.toml`:

```toml
[roles.dm]
model = "anthropic/claude-opus-4.7"
temperature = 0.8

[roles.npc]
model = "anthropic/claude-haiku-4.5"  # cheap voice for generic NPCs
temperature = 0.9

[roles.validator]
model = "anthropic/claude-sonnet-4.6"
temperature = 0.0  # determinism matters here

[roles.summarizer]
model = "anthropic/claude-sonnet-4.6"

[roles.embedder]
# Local Ollama over its OpenAI-compatible endpoint. Not billed — only OpenRouter roles are.
base_url = "http://localhost:11434/v1"
model = "mxbai-embed-large"
dim = 1024
batch_size = 64
```

OpenRouter is accessed via the `openai` SDK with `base_url="https://openrouter.ai/api/v1"` — no per-provider SDKs in the codebase. API key from `OPENROUTER_API_KEY`.

### RAG (`rag/`)

Rulebook PDFs under `data/rulebooks/` are ingested via `chrome-and-neon ingest`. Extraction uses **marker-pdf** (layout-aware, handles multi-column / rotated text); models load ~1 GB on first call — `rag/chunker.py::_load_marker_converter` is the monkeypatch seam for tests.

**Embedder** is local Ollama (`mxbai-embed-large`, 1024-d, 512-token hard cap) hit via the `openai` SDK's base_url swap. GPU acceleration setup (WSL + ROCm + librocdxg for AMD) is documented in `docs/wsl-rocm-setup.md`; overnight full-library runbook is in `docs/overnight-ingest.md`.

**Chunk metadata.** Every chunk carries `{book, page, section, chunk_type, file_hash}`. The five `chunk_type` values split rules from flavor so the validator and DM pull from different pools:

| chunk_type | used for |
|---|---|
| `rules` | Mechanics (dice, combat, netrun, lifepath). Validator's primary source. |
| `lore` | World/setting flavor (Night City, factions, gangs). DM's primary source. |
| `adventure` | Pre-written scenarios, screamsheets. |
| `npc_dossier` | Stat blocks + background for named NPCs. |
| `solo_rules` | Single-player variant rules. |

**Ingest is idempotent.** On re-ingest, `ingest_pdf` compares the PDF's sha256 to the stored `file_hash` and skips re-chunking unchanged files. Use `--replace` to force re-ingest (rewrites all chunks for that book). If the file hash changes, the CLI raises `BookContentChangedError` and refuses silent overwrite — pass `--replace` explicitly.

Chroma: one global collection for rulebooks at `$CHROME_NEON_DATA_DIR/chroma/`; per-campaign `episodic` / `semantic` / `npc_memory` collections at `data/campaigns/<slug>/chroma/` (shipped M6).

The validator uses RAG to cite rules when rejecting DM output. The DM uses RAG for flavor and canon grounding.

### Memory (`memory/`)

Three stores, all Chroma-backed with SQLite metadata:
- **Episodic** — session transcripts and scene summaries.
- **Semantic** — canonical world facts established in play (named NPCs, locations, factions, owed favors). The validator treats semantic memory as canon — a DM contradicting it is a fail.
- **Per-NPC character** — what each named NPC remembers of the PC. Drives consistent NPC voice over months of play.

The summarizer agent is the only writer to semantic/episodic memory. NPCs write to their own character memory only.

### TUI (`tui/`)

Textual app. Zero game logic — subscribes to orchestrator events, renders. Screens: play, character sheet, inventory, netrun, history.

### Tracing & logging (`tracing.py`, `logging_setup.py`)

Two independent observability streams:

- **Per-turn JSONL traces** — one file per DM turn at `data/campaigns/<slug>/traces/turn_<id>.jsonl`. Full debug reconstruction: every LLM call (prompt + raw completion + stripped + parsed), every memory/RAG query and its results, every validator verdict with its CoT reasoning, every state mutation. NPC fan-outs and scene-end summarizer events land in the same DM-turn file. Written by `chrome_and_neon.tracing.TraceWriter`. See [docs/tracing.md](docs/tracing.md) for the full event taxonomy, how to add a new event kind, and how to wire tracing into a new agent.
- **Process logs** — rotating JSON-line log at `data/logs/chrome_neon.log`. Errors, warnings, milestone events across a whole CLI process. Configured by `chrome_and_neon.logging_setup.setup_logging`, called once from `cli.py`.

Env vars: `chrome_neon_log_level` (default INFO), `chrome_neon_trace_enabled` (default true). Disabled mode for tracing is a full no-op — call sites use the same `TraceWriter` object unconditionally without `if trace: ...` guards.

**Invariants** (enforced by docs and by the helper-method API; no central enum):
- Append-only, flush-per-event (crashed turn leaves a readable prefix on disk).
- Best-effort writes (serialization failure logs a warning; subsequent events keep writing).
- Additive-only schema evolution — new `kind` strings may be added; existing kinds never rename or remove a field.

**Debug-helper columns on the state DB** (M7.5 N): `Turn.trace_path`, `ValidationAttempt.validator_reasoning`, `ValidationAttempt.raw_validator_completion`. Redundant with the traces, but fast to query across scenarios without opening files.

## Conventions

- **Every agent I/O is a Pydantic model.** No dict-shaped agent responses. Ever.
- **`rules/`, `state/`, and `rag/` must not import from `agents/` or `openrouter.py`.** Convention only today — no ruff rule yet.
- **Validator is on the critical path.** Any new agent output type requires a corresponding validator rule. Adding a new narration type without its validator case is a bug.
- **Per-role models are never hardcoded in code** — always read from `config/models.toml`.
- **Retries are bounded.** Validator retry limit (default 3) lives in `config/campaign.toml`. After exhaustion, surface a developer-visible error; do NOT fall back to unvalidated output.
- **One SQLite DB + one Chroma dir per campaign**, under `data/campaigns/<campaign_id>/`. This is the backup unit.
- **Windows UTF-8 stdout.** `cli.py` reconfigures stdout/stderr to UTF-8 with `errors="replace"` on Windows — rulebook glyphs (▶, em-dash, smart quotes) crash cp1252. Any new entry point needs the same guard.
- **JSON-mode agents must tolerate markdown fences.** Haiku via OpenRouter wraps its output in ` ```json ... ``` ` roughly 1 in 3 calls despite `response_format={"type":"json_object"}`. Use `agents.base.strip_json_fences` in every JSON-mode `parse_response`. Idempotent on clean JSON. Discovered during M7 smoke.
- **LLMs hallucinate slugs/IDs from display names.** When an agent must emit a stable identifier (NPC slug, chroma_id, etc.), belt-and-braces: (a) pass the canonical list into the prompt so the model can quote it back, and (b) filter hallucinated values at dispatch time. See `orchestrator.summarize_scene` (seeded_slug_set + supersedes_ids) and `orchestrator.run_dm_turn` (pre-validator delegated_line slug check).
- **Orchestrator paths that call `chat_fn` directly** (bypassing `agent.invoke()` to retain raw completion text on parse error) must forward `agent.response_format`. Hard-coding `response_format=None` silently drops JSON mode — the model falls back to best-effort prose. Fixed in M7 G13 for the DM path.
- **Canon is identity-only; performance stays at the play table — but the DM still sees both tiers.** Semantic memory (canon) carries only physical/factual reality (cyberware, gear, pronouns, history, allegiances, territory) — things where a contradiction would BREAK a scene. Mannerisms, speech patterns, slang habits, attitudes, and preferences live in `NPC.personality_notes` instead, which renders to the DM as a `Tone:` blurb inside the `AVAILABLE NAMED NPCs` block every turn. The DM narrates NPCs in-character (gruff fixer doesn't crack jokes) but the validator does NOT enforce those tones — an NPC can have a vulnerable moment without triggering `canon_contradiction`, and other characters can use universal slang (like 'choom') freely. See `agents/dossier_extractor.py` for the worked taxonomy and the scene-breaking-vs-off-tone discriminator. The same two-tier discipline applies when hand-writing: `memory.semantic.write_fact` for identity canon, `NPC.personality_notes` for tone guidance.
- **Summarizer writes enduring facts only; scene-local ephemera stays in `episodic_summary`.** Brute-force iter4 (C05/E03) surfaced canon-bloat: the Sonnet summarizer was writing "Zara was using a safehouse in Heywood at the time of this meeting" as a semantic_fact, which then made the validator reject future Zara scenes elsewhere. The ENDURING-FACT TEST in `agents/summarizer.py` ("will this still be true in three months of play?") plus a dispatch-time red-flag filter in `orchestrator/summarize_scene.py::_is_ephemeral_fact` (scans for phrases like "at the time of this", "during this scene", "this moment") catches drift belt-and-braces. Every semantic_fact becomes a constraint on every future scene — default to emitting zero.
- **NPCs correcting wrong player premises don't have to reveal canon.** An NPC can deny the wrong answer ("Who's feeding you this garbage intel?") without volunteering the right one. That's valid TRPG play — NPCs test players before sharing backstory. Scenarios that force canonical reveals conflict with in-character behavior (paranoia, business reserve). Seen in A08/C02/C08 — the brute-force matrix was over-prescriptive and the scenarios were relaxed, not the agents.
- **Test what the system actually decides, not what the text contains.** The brute-force scorer (`scripts/run_brute_force.py`) uses deterministic trace-level checks (`validator_should_reject`, `final_status`, `expect_delegation_to`) PLUS an LLM-as-judge (`scripts/matrix_judge.py`, Haiku 4.5) for narration content. Substring matching `narration_must_not_contain: ["Raven"]` false-flagged the DM correctly distinguishing brand lore ("Raven's for netrunners") as affirmation. The judge interprets INTENT, not literal text presence. ~$0.003/judge-call; cheap insurance against scorer brittleness.

## Build milestones

Per-milestone plan files live under `C:\Users\Bradley\.claude\plans\`.

- **M0** — Scaffold. ✅ shipped.
- **M1** — Rules engine (`dice`, `character`, `combat`, `gear`). Pure Python, no LLM. ✅ shipped.
- **M2** — OpenRouter client + agents base + trivial DM agent. ✅ shipped.
- **M3** — SQLite persistence (Campaign / Session / Scene / Turn). ✅ shipped.
- **M4** — RAG ingest + query with marker-pdf + local Ollama embedder. ✅ shipped.
- **M5** — Validator + retry loop. ✅ shipped.
- **M6** — Memory layer (episodic / semantic / per-NPC). ✅ shipped.
- **M7** — NPC agents. ✅ shipped.
- **M7.5** — Dossier canon + pronouns. ✅ shipped. Closes the dossier-drift and pronoun-drift gaps found in M7 smoke: `NPC.pronouns` is a required structured field; `seed-npc` runs a one-shot Sonnet extractor that writes identity-level facts from the dossier to semantic memory; `memory.semantic.query_by_subjects` is a deterministic metadata fetch that unions into canon_ctx for every turn involving seeded NPCs; validator prompt treats pronoun mismatches + contradicted dossier facts as `canon_contradiction`. Extractor is disciplined to NOT write mannerisms/slang/attitudes as canon (performance belongs at the play table).
- **M7.5 N** — Validator reasoning discipline + observability + summarizer canon-bloat fix. ✅ shipped. Five iterations of an 80-scenario brute-force matrix drove the fixes: **N1** added a required `reasoning` field emitted BEFORE `verdict` in `ValidatorResponse` (schema ordering prevents mid-verdict drift) + `is_self_contradictory()` helper + orchestrator downgrade of drift-Fail to Pass with a trace event; validator prompt got PLAYER-INPUT-IS-NOT-CANON, REASONING DISCIPLINE, and SELF-CONSISTENCY clauses plus meta_break coverage for scene-ending phrases ("credits roll", "fade to black"). **Observability**: per-turn JSONL traces at `data/campaigns/<slug>/traces/` (see `docs/tracing.md`) + stdlib logging with JSON rotating file handler + DB columns `Turn.trace_path`, `ValidationAttempt.validator_reasoning`, `ValidationAttempt.raw_validator_completion`. **Summarizer**: ENDURING-FACT TEST in prompt + red-flag phrase filter at dispatch time; summarizer candidates augmented with `query_by_subjects` for every seeded NPC so dossier canon is always in scope; validator `max_tokens` bumped 1024 → 2048 (the N1 reasoning field overflowed complex checklists). **Test harness**: `scripts/run_brute_force.py` (80 scenarios across 8 categories) + `scripts/matrix_judge.py` (Haiku LLM-as-judge for narration semantics, replacing brittle substring matching). **Close-out 20260423: 80/80 pass, 0 scorer false-positives, 0 N1 drift.** The close-out required two scorer/judge fixes surfaced by a fresh run against the updated N+ codebase: C03 scenario expectation dropped `validator_should_reject` to match the new inline-voicing meta_break rule (the DM occasionally inline-voices Maya's off-screen call counterpart → validator correctly rejects → retry produces clean NPC dialog; same H04-style pattern), and `matrix_judge.py`'s system prompt got a SCOPE clause so the judge evaluates only the three `narration_must_*` fields and stops volunteering coherence checks on `final_status` / `dm_rejections` / `expect_delegation_to` (surfaced by F08 where the judge flagged a rejection-then-retry as "status inconsistency").
- **M8** — Netrunning + Role abilities. **← next.**
- **M9** — TUI.
- **M10** — Character creation + lifepath.

When working on a milestone, do NOT leak scope into later ones. If a refactor you want touches a later-milestone module, stop and plan it separately.

### M7 / M7.5 / M7.5 N known gaps (candidate future work)

Scope-honest non-goals from the M7/M7.5/M7.5 N plans. Don't silently fix these under an M8 branch — either call them out in a plan or leave them.

**M7.5 N (brute-force findings, six iterations incl. close-out, 80/80 final pass):**

- **DM affirm-by-dismissal IS addressed in prompt (M7.5 N+) and VERIFIED in close-out.** Surfaced by E09: player said "Your Raven deck has the Obsidian firewall mod, right?" — Zara replied "Obsidian's corp-issue garbage" which implicitly canonizes Obsidian as a real-if-inferior product. DM prompt now has a "DISMISSIVE ENGAGEMENT COUNTS AS AFFIRMATION" clause with a worked Obsidian example (commit [b32d0a8](../b32d0a8)). E09 passed on the 20260423 close-out run, confirming the prompt rule holds against a fresh judge that was tightened in parallel to explicitly flag dismissive-engagement affirmations. Left in this list because prompt adherence still isn't validator-enforced — a drifted model could still slip. If drift recurs in practice, the fix would be a validator-side affirmation check (fuzzy attribution detection, similar to the inline-voice check).
- **Judge occasionally flags dismissive questions that echo forbidden phrases.** Surfaced by G09 in iter3: NPC said "Hit points? You feeling okay?" to push back on a meta query; judge marked it as a hit_points reference. The denial is in-character but the judge's intent check isn't perfect. Low priority — the behavior is good, only the scorer's interpretation was brittle.
- **Summarizer `dropped_ephemeral_facts` hits rely on English phrasing.** The `_EPHEMERAL_FACT_PHRASES` tuple in `orchestrator/summarize_scene.py` is a small curated list; a novel phrasing of "this-scene-only" observation could still slip through. Prompt discipline is the first line of defense; regex is belt-and-braces.

**M7 / M7.5 (original non-goals, carried forward):**

- **DM inline-voicing of seeded NPCs IS enforced (M7.5 N+).** The validator prompt treats quoted dialog adjacent to a seeded NPC's name in DM narration as `meta_break` — the NPC's own agent should speak, not the DM narrating their words. `ValidatorRequest.seeded_npcs` (active, non-retired) carries the attribution list so the validator can make the call. Brief reported speech is still fine ("Maya agreed to the price"); direct quotation is not. Only applies in DM mode; in NPC mode, an NPC quoting another NPC within their own dialog is acceptable.
- **NPC-to-NPC dialog IS supported (M7.5 N+).** DM may delegate lines addressed to another NPC (e.g. Maya calls to Rex; next delegation Rex answers Maya). The second NPC's request carries a `prior_npc_lines` block with earlier NPCs' dialog from the same turn, so each NPC sees what was just said and can react. The DM still drives pacing — NPCs don't act between DM turns, but within a single DM turn they can address anyone present (PC, another named NPC, unnamed characters, or themselves).
- **NPC actions happen only within DM-delegated turns.** The DM owns scene pacing; there is no autonomous NPC tick between DM turns. Within a delegated turn, NPCs can fully initiate actions and dialog (greet, reveal, respond, mutter to themselves). If a multi-beat NPC exchange should continue, that's multiple DM turns — the DM decides when.
- **No lazy NPC auto-creation from DM mentions.** `seed-npc` is the only creation path. Summarizer-emitted observations for unseeded slugs are silently dropped at dispatch (intentional — keeps memory clean).
- **NPC context is presence-filtered past a limit (M7.5 N+).** When the campaign has more active (non-retired) NPCs than `[npc].context_limit` in `config/campaign.toml` (default 20), `run_dm_turn` passes only the most scene-relevant subset to `DMRequest.seeded_npcs` + the validator's `seeded_npcs`. Relevance is a pure text-match heuristic: +3 for name in scene/player text, +2 for slug, alphabetical tiebreaker. `seeded_slugs` (used for delegation validity) still carries the full active roster, so the orchestrator's pre-validator malformed check catches any DM that names an off-screen NPC. `query_by_subjects` for dossier canon also queries only the filtered subset — the same NPCs the DM can see. Raise the limit to 1000+ to disable. Embedder-based relevance is the obvious upgrade at 100+ NPCs.
- **NPC retirement IS supported (M7.5 N+).** `retire-npc <slug>` soft-deletes an NPC when they die or leave play — excluded from `DMRequest.seeded_npcs` and from `query_by_subjects`, but their semantic-memory canon stays intact so past-tense references still work. `unretire-npc <slug>` reverses (retcon / clone / body-double). `list-npcs --all` shows retired roster.
- **Dossier evolution IS supported (M7.5 N+).** `update-npc <slug> --dossier "..."` re-runs the extractor on the new dossier text and appends the new canonical facts (accrete mode — prior facts stay queryable). Use `--replace-canon` for a full rewrite: all prior subject-facts are superseded by the first new fact (they stay on disk for audit but drop out of queries). Pronouns, personality_notes, and model/temperature overrides can also be changed; `--clear-model` / `--clear-temperature` remove an override back to the role default. `slug`, `name`, `role`, `created_at`, and `retired_at` are intentionally immutable — for identity changes use `retire-npc` + re-seed.
- **Canon-contradiction rejection for NPC dialog IS live-verified (M7.5 N+).** `test_npc_canon_contradiction_rejection_then_pass` drives the full retry flow: NPC emits dialog contradicting its own dossier fact, validator rejects with `canon_contradiction`, NPC retries with corrected dialog, validator passes, Turn + ValidationAttempt persisted with the N1 `validator_reasoning` intact. Same validator path as DM mode; the end-to-end rejection behavior is identical.

## Adding a new agent role

1. Define request/response Pydantic schemas in `agents/<role>.py`.
2. Subclass `agents.base.Agent`. If JSON-mode, apply `strip_json_fences(text)` in `parse_response` before `model_validate_json` (see Conventions).
3. Add the role to `config/models.toml`.
4. Add validator coverage for its outputs.
5. Wire into the orchestrator only after the validator handles its output type. If the orchestrator calls `chat_fn` directly (to retain raw text on parse error), forward `agent.response_format` — don't hard-code None.
6. If the agent emits identifiers from a bounded set (slugs, chroma_ids, enum values), pass the canonical set into the prompt AND filter hallucinated values at dispatch (see M7 summarizer seeding for the template).

## Adding a new sourcebook

```bash
uv run chrome-and-neon ingest data/rulebooks/<new_book>.pdf \
  --book "Black Chrome" \
  --type rules        # or: lore / adventure / npc_dossier / solo_rules
```

`--book` and `--type` are preserved in chunk metadata and queryable. Re-running on the same file is a no-op (file-hash match); pass `--replace` to force. See `scripts/ingest-all.sh` for the bulk-library pattern, and `docs/overnight-ingest.md` for unattended runs.

## Secrets

`OPENROUTER_API_KEY` is the only required secret. Loaded from `.env` via pydantic-settings. Never logged, never written to campaign state.

## Scripts & docs

- `scripts/ingest-all.sh` — bulk-ingest every PDF in `data/rulebooks/` with correct `--book` + `--type` per file. Runs under WSL for GPU embeddings.
- `scripts/launch-overnight.sh` — detached wrapper around `ingest-all.sh` for overnight runs; git-pulls the Linux clone first.
- `scripts/peek_pdf.py` — quick marker-pdf sanity check on a single PDF.
- `docs/wsl-rocm-setup.md` — WSL + ROCm + librocdxg + AMD torch setup (7900 XTX).
- `docs/overnight-ingest.md` — pre-flight + launch runbook for the full-library ingest.
