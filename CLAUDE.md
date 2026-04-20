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
uv run chrome-and-neon narrate "<scene>" --player "<input>"   # one DM turn

# RAG
uv run chrome-and-neon ingest <pdf> --book "<Label>" --type <chunk_type>  # --replace to force
uv run chrome-and-neon rag-query "<text>" --type rules --type lore --top-k 5

# Develop
uv run pytest                              # full suite
uv run pytest tests/test_combat.py -k crit # single test / pattern
uv run ruff check . && uv run ruff format .
uv run mypy src/chrome_and_neon/rules src/chrome_and_neon/state src/chrome_and_neon/memory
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

- `agents/base.py` — `Agent[Req, Resp]` generic base: typed build_messages / parse_response / invoke, chat_fn injected for testability.
- `agents/dm.py` — narrates scenes, requests checks, delegates dialog to NPCs.
- `agents/validator.py` — **M5, next.** Checks DM/NPC output against rules engine and canon. Returns `Pass` or `Fail(reason)`; orchestrator re-prompts on fail up to `validator.max_retries` (config/campaign.toml). **The player never sees rejected output.**
- `agents/npc.py` — **M7.** Factory spawning per-NPC instances with their own memory scope.
- `agents/summarizer.py` — **M6.** Post-scene, condenses transcript into episodic + semantic + per-NPC memory.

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

Chroma: one global collection for rulebooks at `$CHROME_NEON_DATA_DIR/chroma/`; per-campaign collections for world lore land in M6.

The validator uses RAG to cite rules when rejecting DM output. The DM uses RAG for flavor and canon grounding.

### Memory (`memory/`)

Three stores, all Chroma-backed with SQLite metadata:
- **Episodic** — session transcripts and scene summaries.
- **Semantic** — canonical world facts established in play (named NPCs, locations, factions, owed favors). The validator treats semantic memory as canon — a DM contradicting it is a fail.
- **Per-NPC character** — what each named NPC remembers of the PC. Drives consistent NPC voice over months of play.

The summarizer agent is the only writer to semantic/episodic memory. NPCs write to their own character memory only.

### TUI (`tui/`)

Textual app. Zero game logic — subscribes to orchestrator events, renders. Screens: play, character sheet, inventory, netrun, history.

## Conventions

- **Every agent I/O is a Pydantic model.** No dict-shaped agent responses. Ever.
- **`rules/`, `state/`, and `rag/` must not import from `agents/` or `openrouter.py`.** Convention only today — no ruff rule yet.
- **Validator is on the critical path.** Any new agent output type requires a corresponding validator rule. Adding a new narration type without its validator case is a bug.
- **Per-role models are never hardcoded in code** — always read from `config/models.toml`.
- **Retries are bounded.** Validator retry limit (default 3) lives in `config/campaign.toml`. After exhaustion, surface a developer-visible error; do NOT fall back to unvalidated output.
- **One SQLite DB + one Chroma dir per campaign**, under `data/campaigns/<campaign_id>/`. This is the backup unit.
- **Windows UTF-8 stdout.** `cli.py` reconfigures stdout/stderr to UTF-8 with `errors="replace"` on Windows — rulebook glyphs (▶, em-dash, smart quotes) crash cp1252. Any new entry point needs the same guard.

## Build milestones

Per-milestone plan files live under `C:\Users\Bradley\.claude\plans\`.

- **M0** — Scaffold. ✅ shipped.
- **M1** — Rules engine (`dice`, `character`, `combat`, `gear`). Pure Python, no LLM. ✅ shipped.
- **M2** — OpenRouter client + agents base + trivial DM agent. ✅ shipped.
- **M3** — SQLite persistence (Campaign / Session / Scene / Turn). ✅ shipped.
- **M4** — RAG ingest + query with marker-pdf + local Ollama embedder. ✅ shipped.
- **M5** — Validator + retry loop. **Critical milestone. ← next.**
- **M6** — Memory layer (episodic / semantic / per-NPC).
- **M7** — NPC agents.
- **M8** — Netrunning + Role abilities.
- **M9** — TUI.
- **M10** — Character creation + lifepath.

When working on a milestone, do NOT leak scope into later ones. If a refactor you want touches a later-milestone module, stop and plan it separately.

## Adding a new agent role

1. Define request/response Pydantic schemas in `agents/<role>.py`.
2. Subclass `agents.base.Agent`.
3. Add the role to `config/models.toml`.
4. Add validator coverage for its outputs.
5. Wire into the orchestrator only after the validator handles its output type.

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
