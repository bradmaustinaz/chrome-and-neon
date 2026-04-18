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
uv run chrome-and-neon ingest <pdf>        # add a rulebook to RAG
uv run chrome-and-neon new-campaign <name>

# Develop
uv run pytest                              # full suite
uv run pytest tests/test_combat.py -k crit # single test / pattern
uv run ruff check . && uv run ruff format .
uv run mypy src/chrome_and_neon/rules src/chrome_and_neon/state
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
- `rules/combat.py` — rounds, actions, armor SP and ablation, crit injuries table.
- `rules/netrun.py` — NET architecture, programs, ICE, per-round actions.
- `rules/roles.py` — role abilities for all 10 Roles.
- `state/` — SQLModel schema + migrations. One SQLite DB per campaign under `data/campaigns/<id>/state.db`.

**If a check is needed, the agent requests it; the engine rolls; the engine returns the outcome.** Agents narrate outcomes, never invent them.

### Agent layer (`agents/`, `orchestrator/`)

Every agent is a Pydantic-typed function. Every request and response has a schema — no free-form JSON parsing.

- `agents/dm.py` — narrates scenes, requests checks, delegates dialog to NPCs.
- `agents/npc.py` — factory that spawns per-NPC instances with their own memory scope.
- `agents/validator.py` — checks DM/NPC output against the rules engine and stored canon. Returns `Pass` or `Fail(reason)`. On fail, the orchestrator re-prompts with the reason (up to the configured retry limit). **The player never sees rejected output.**
- `agents/summarizer.py` — post-scene, condenses the transcript into episodic + semantic + per-NPC memory.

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
model = "openai/text-embedding-3-large"
```

OpenRouter is accessed via the `openai` SDK with `base_url="https://openrouter.ai/api/v1"` — no per-provider SDKs in the codebase. API key from `OPENROUTER_API_KEY`.

### RAG (`rag/`)

Rulebook PDFs under `data/rulebooks/` are ingested once via `chrome-and-neon ingest`. Chunks preserve `{book, page, section}` metadata so retrieval can be filtered (e.g., "only Netrunning sections of the Core Rulebook"). Chroma persistent client; one global collection for rulebooks, one per-campaign for world-specific lore.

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
- **`rules/` and `state/` must not import from `agents/` or `openrouter.py`.** Enforced by a ruff rule once M1 lands.
- **Validator is on the critical path.** Any new agent output type requires a corresponding validator rule. Adding a new narration type without its validator case is a bug.
- **Per-role models are never hardcoded in code** — always read from `config/models.toml`.
- **Retries are bounded.** Validator retry limit (default 3) lives in `config/campaign.toml`. After exhaustion, surface a developer-visible error; do NOT fall back to unvalidated output.
- **One SQLite DB + one Chroma dir per campaign**, under `data/campaigns/<campaign_id>/`. This is the backup unit.

## Build milestones

The project is built in numbered milestones. Current status lives in the plan file for each milestone under `C:\Users\Bradley\.claude\plans\`.

- **M0** — Scaffold (this commit).
- **M1** — Rules engine (`dice`, `character`, `combat`, `gear`). Pure Python, no LLM.
- **M2** — OpenRouter client + agents base + trivial DM agent.
- **M3** — SQLite persistence (Campaign / Session / Scene).
- **M4** — RAG ingest + query.
- **M5** — Validator + retry loop. **Critical milestone.**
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
uv run chrome-and-neon ingest data/rulebooks/<new_book>.pdf --book "Black Chrome"
```

The `--book` label is preserved in chunk metadata and queryable.

## Secrets

`OPENROUTER_API_KEY` is the only required secret. Loaded from `.env` via pydantic-settings. Never logged, never written to campaign state.
