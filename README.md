# Chrome & Neon

A single-player, text-based **Cyberpunk RED** TRPG engine. You play one PC; a DM agent and per-NPC agents running on [OpenRouter](https://openrouter.ai) voice everything else. A deterministic rules engine owns all mechanics. A validator agent silently rejects and retries outputs that break rules or canon — drift never reaches you.

**Status:** pre-alpha. M0–M7.5 N+ shipped (rules engine, persistence, RAG, validator, memory, NPC agents with dossier canon + pronouns + reasoning discipline + observability). M8 (Netrunning + Role abilities) is next; M9 (TUI) and M10 (character creation) follow. See [CLAUDE.md](CLAUDE.md) for per-milestone detail.

## Install

Requires Python 3.12+.

```bash
# install uv if you don't have it
pip install uv

# install deps
uv sync

# set your OpenRouter key
cp .env.example .env
# edit .env and add OPENROUTER_API_KEY=sk-or-...
```

## Add rulebooks (M4+)

Drop your legally-owned Cyberpunk RED PDFs into `data/rulebooks/` and run:

```bash
uv run chrome-and-neon ingest data/rulebooks/core-rulebook.pdf --book "Core Rulebook"
uv run chrome-and-neon ingest data/rulebooks/world-of-cyberpunk.pdf --book "World of Cyberpunk"
```

Rulebooks are chunked with `{book, page, section}` metadata so the DM and validator can cite them.

## Play (M9+)

```bash
uv run chrome-and-neon new-campaign "Neon Requiem"
uv run chrome-and-neon
```

## Per-role model config

Edit `config/models.toml` to pick which OpenRouter model voices each role (DM, NPC, validator, summarizer, embedder). Mix a strong model for the DM with cheaper models for generic NPCs to control cost.

## Architecture

See `CLAUDE.md` for the full layering and conventions.

## License

Proprietary. Cyberpunk RED™ is the property of R. Talsorian Games — this project is a personal, non-commercial tool and does not distribute any sourcebook content.
