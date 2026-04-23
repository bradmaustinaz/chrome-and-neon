"""Command-line entry point."""

from __future__ import annotations

import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from sqlalchemy import Engine

    from chrome_and_neon.agents.summarizer import SummarizerAgent
    from chrome_and_neon.config import Settings
    from chrome_and_neon.memory.store import CampaignMemoryStore
    from chrome_and_neon.rag.embedder import OllamaEmbedder

# Windows terminals default stdout/stderr to the ANSI codepage (e.g. cp1252),
# which crashes when rulebook PDFs surface glyphs outside that range (▶, “, —,
# …). Force UTF-8 with `errors="replace"` so the CLI degrades gracefully on
# junk characters instead of raising UnicodeEncodeError mid-output.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(_stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(
    name="chrome-and-neon",
    help="Single-player Cyberpunk RED TRPG engine.",
    no_args_is_help=False,
)

# Exposed at module scope so tests can monkeypatch before calling narrate.
# Set to the real RAG closure on first narrate call; tests pre-patch with raising=False.
_rag_query_fn = None
# Same monkeypatch seam for the memory-query closure (episodic + semantic).
_memory_query_fn = None


def _build_memory_stack(
    settings: Settings, data_dir: Path, slug: str
) -> tuple[Engine, CampaignMemoryStore, OllamaEmbedder, SummarizerAgent]:
    """Construct the engine + memory store + embedder + summarizer.

    Shared setup for `narrate`, `end-scene`, `end-session`. The caller
    is responsible for `engine.dispose()`.
    """
    from chrome_and_neon.agents.summarizer import SummarizerAgent
    from chrome_and_neon.memory.store import CampaignMemoryStore
    from chrome_and_neon.openrouter import OpenRouterClient, with_transient_retries
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.state.db import open_engine

    client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
    summ_cfg = settings.models.summarizer
    emb_cfg = settings.models.embedder
    summ_chat = with_transient_retries(client.chat)
    summarizer_agent = SummarizerAgent(
        chat_fn=summ_chat,
        model=summ_cfg.model,
        temperature=summ_cfg.temperature,
        max_tokens=summ_cfg.max_tokens,
    )
    embedder = OllamaEmbedder(
        base_url=emb_cfg.base_url,
        model=emb_cfg.model,
        dim=emb_cfg.dim,
        batch_size=emb_cfg.batch_size,
        api_key=emb_cfg.api_key,
    )
    memory_store = CampaignMemoryStore.open(data_dir, slug)
    engine = open_engine(data_dir, slug)
    # Auto-apply additive migrations (idempotent). Existing campaigns
    # created under older schemas pick up new columns here -- otherwise
    # `retired_at`, `trace_path`, etc. would be missing and queries fail.
    from chrome_and_neon.state.db import init_db

    init_db(engine)
    return engine, memory_store, embedder, summarizer_agent


def _resolve_campaign_slug(settings: Settings, campaign: str | None) -> str:
    """Resolve the campaign slug: explicit override > active pointer.

    Errors and exits with code 1 if no campaign is resolvable, or if the
    resolved slug's `state.db` does not exist. Shared between `narrate`,
    `end-scene`, and `end-session`.
    """
    from chrome_and_neon.state.db import get_active_slug

    data_dir = settings.env.chrome_neon_data_dir
    slug = campaign or get_active_slug(data_dir)
    if slug is None:
        typer.secho(
            "No active campaign. Run `chrome-and-neon new-campaign <name>` first, "
            "or pass --campaign <slug>.",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    db_path = data_dir / "campaigns" / slug / "state.db"
    if not db_path.is_file():
        typer.secho(f"Campaign {slug!r} not found at {db_path}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    return slug


def _scene_seed(scene: object | None) -> str:
    """Best-effort scene_description string for the end-* flush commands.

    `maybe_summarize_scene` uses the scene_description both as the
    semantic-candidate retrieval seed AND as the summarizer's prompt
    context — a placeholder string like "(scene-end flush)" wastes
    both. Prefer `scene.description`, fall back to `scene.title`, then
    to a generic marker so the call doesn't fail.
    """
    if scene is None:
        return "(scene-end flush)"
    desc = getattr(scene, "description", None)
    if desc:
        return str(desc)
    title = getattr(scene, "title", None)
    if title:
        return str(title)
    return "(scene-end flush)"


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        typer.echo("chrome-and-neon: use --help to see commands. TUI lands in M9.")


@app.command()
def ingest(
    pdf: Path = typer.Argument(
        ...,
        help="Path to the rulebook PDF.",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
    book: str = typer.Option(
        ..., help='Label preserved in chunk metadata (e.g. "Cyberpunk RED Core").'
    ),
    type: str = typer.Option(
        ...,
        "--type",
        help="Chunk type — one of: rules, lore, adventure, npc_dossier, solo_rules.",
    ),
    replace: bool = typer.Option(
        False,
        "--replace",
        help="Delete all existing chunks for this book before ingesting.",
    ),
) -> None:
    """Ingest a rulebook PDF into the RAG store."""
    from chrome_and_neon.config import Settings
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.rag.ingest import BookContentChangedError, ingest_pdf
    from chrome_and_neon.rag.store import RulebookStore

    valid_types = {"rules", "lore", "adventure", "npc_dossier", "solo_rules"}
    if type not in valid_types:
        typer.secho(
            f"Invalid --type {type!r}. Must be one of: {', '.join(sorted(valid_types))}",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    emb_cfg = settings.models.embedder
    embedder = OllamaEmbedder(
        base_url=emb_cfg.base_url,
        model=emb_cfg.model,
        dim=emb_cfg.dim,
        batch_size=emb_cfg.batch_size,
        api_key=emb_cfg.api_key,
    )
    store = RulebookStore.open(settings.env.chrome_neon_data_dir)
    try:
        report = ingest_pdf(
            pdf_path=pdf,
            book=book,
            chunk_type=type,  # type: ignore[arg-type]  # validated above
            embedder=embedder,
            store=store,
            replace=replace,
        )
    except BookContentChangedError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        sys.exit(1)

    if report.skipped:
        typer.echo(f"Already ingested {report.book} (same file hash) — nothing to do.")
    else:
        typer.echo(
            f"Ingested {report.chunks_upserted} chunks from {report.book} "
            f"({report.pages} pages) in {report.elapsed_s:.1f}s"
        )


@app.command("rag-query")
def rag_query_cmd(
    text: str = typer.Argument(..., help="Query text."),
    type: list[str] = typer.Option(..., "--type", help="Chunk types to search (repeatable)."),
    top_k: int = typer.Option(5, "--top-k", help="Maximum number of results."),
    book: str | None = typer.Option(None, "--book", help="Restrict to chunks from one book name."),
) -> None:
    """Debug/smoke command: run a RAG query and print the top-k results."""
    from chrome_and_neon.config import Settings
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.rag.query import query as rag_query_fn
    from chrome_and_neon.rag.store import RulebookStore

    valid_types = {"rules", "lore", "adventure", "npc_dossier", "solo_rules"}
    bad = [t for t in type if t not in valid_types]
    if bad:
        typer.secho(
            f"Invalid --type {bad!r}. Must be from: {', '.join(sorted(valid_types))}",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    emb_cfg = settings.models.embedder
    embedder = OllamaEmbedder(
        base_url=emb_cfg.base_url,
        model=emb_cfg.model,
        dim=emb_cfg.dim,
        batch_size=emb_cfg.batch_size,
        api_key=emb_cfg.api_key,
    )
    store = RulebookStore.open(settings.env.chrome_neon_data_dir)
    citations = rag_query_fn(
        text,
        chunk_types=type,  # type: ignore[arg-type]
        top_k=top_k,
        book=book,
        embedder=embedder,
        store=store,
    )
    if not citations:
        typer.echo("No results.")
        return
    for c in citations:
        header = f"[{c.score:.2f}] {c.book} p.{c.page}"
        if c.section:
            header += f" §{c.section}"
        typer.echo(header)
        preview = c.text[:200].replace("\n", " ")
        typer.echo(f"       {preview}{'...' if len(c.text) > 200 else ''}")


@app.command("new-campaign")
def new_campaign(
    name: str,
    slug: str | None = typer.Option(None, "--slug", help="Override the auto-generated slug."),
) -> None:
    """Create a new campaign DB under `$CHROME_NEON_DATA_DIR/campaigns/<slug>/`."""
    from chrome_and_neon.config import Settings
    from chrome_and_neon.state.db import set_active_slug
    from chrome_and_neon.state.repo import CampaignExistsError, create_campaign

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    try:
        info = create_campaign(settings.env.chrome_neon_data_dir, name=name, slug=slug)
    except CampaignExistsError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        sys.exit(1)
    except ValueError as exc:  # e.g. empty slug
        typer.secho(f"Invalid name: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    set_active_slug(settings.env.chrome_neon_data_dir, info.slug)
    typer.echo(f"Created campaign {info.slug!r} ({info.name}). Active.")


@app.command("seed-npc")
def seed_npc_cmd(
    slug: str = typer.Argument(..., help="Unique slug for the NPC (^[a-z0-9-]+$)."),
    name: str = typer.Option(..., "--name", help="Display name, e.g. 'Maya Luxembourg'."),
    role: str = typer.Option(..., "--role", help="CP RED role (fixer, solo, netrunner, ...)."),
    pronouns: str = typer.Option(
        ...,
        "--pronouns",
        help="Pronouns as the NPC uses them ('she/her', 'they/them', etc.). Required.",
    ),
    dossier: str | None = typer.Option(
        None,
        "--dossier",
        help="Dossier prose inline (alternative to --dossier-file).",
    ),
    dossier_file: Path | None = typer.Option(
        None,
        "--dossier-file",
        help="Path to a text file whose contents become the dossier.",
    ),
    model: str | None = typer.Option(
        None, "--model", help="Override [roles.npc].model for this NPC."
    ),
    temperature: float | None = typer.Option(
        None,
        "--temperature",
        help="Override [roles.npc].temperature for this NPC.",
    ),
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Create a named NPC the DM can delegate dialog to.

    Extracts canonical facts from the dossier at seed time (one Sonnet call
    per NPC) and writes them to semantic memory under the NPC's display name.
    From that moment, validator + DM + NPC agents all treat those facts as
    campaign canon -- DM can't invent a "Kiroshi cyberarm" if the dossier
    says Militech, summarizer can't launder drift back into canon.
    """
    from datetime import UTC, datetime

    from chrome_and_neon.agents.dossier_extractor import (
        DossierExtractorAgent,
        DossierExtractorProtocolError,
        DossierExtractRequest,
    )
    from chrome_and_neon.config import Settings
    from chrome_and_neon.memory import semantic as memory_semantic
    from chrome_and_neon.memory.store import CampaignMemoryStore
    from chrome_and_neon.openrouter import OpenRouterClient, with_transient_retries
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.state.db import open_engine
    from chrome_and_neon.state.repo import create_npc

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    if dossier is None and dossier_file is None:
        typer.secho(
            "Provide --dossier 'prose...' or --dossier-file PATH.",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)
    if dossier is not None and dossier_file is not None:
        typer.secho(
            "Pass either --dossier or --dossier-file, not both.",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    dossier_text = (
        dossier_file.read_text(encoding="utf-8") if dossier_file is not None else (dossier or "")
    )

    data_dir = settings.env.chrome_neon_data_dir
    campaign_slug = _resolve_campaign_slug(settings, campaign)

    # 1. Extract dossier facts BEFORE writing the NPC row. If extraction
    # fails, no NPC row exists and the user can retry cleanly after fixing
    # the underlying issue (usually network / API key).
    ext_cfg = settings.models.dossier_extractor
    client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
    extractor = DossierExtractorAgent(
        chat_fn=with_transient_retries(client.chat),
        model=ext_cfg.model,
        temperature=ext_cfg.temperature,
        max_tokens=ext_cfg.max_tokens,
    )
    try:
        extract_response = extractor.invoke(
            DossierExtractRequest(
                npc_slug=slug,
                npc_name=name,
                npc_role=role,
                pronouns=pronouns,
                dossier_text=dossier_text,
            )
        )
    except DossierExtractorProtocolError as exc:
        typer.secho(
            f"[dossier extractor protocol error] {exc}. "
            "The extractor returned malformed JSON -- check model/prompt config. "
            "NPC was NOT created; re-run seed-npc after resolving.",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    # 2. Create the NPC row (including the personality_notes the extractor
    # produced -- that's DM tone guidance, stored on the NPC row so every
    # turn can render it in the AVAILABLE NAMED NPCs block).
    engine = open_engine(data_dir, campaign_slug)
    try:
        create_npc(
            engine,
            slug=slug,
            name=name,
            role=role,
            pronouns=pronouns,
            personality_notes=extract_response.personality_notes,
            dossier_text=dossier_text,
            model_override=model,
            temperature_override=temperature,
        )
    except ValueError as exc:  # bad slug regex
        typer.secho(f"Invalid NPC: {exc}", fg=typer.colors.RED, err=True)
        engine.dispose()
        sys.exit(1)
    except Exception as exc:  # IntegrityError (duplicate slug) etc.
        typer.secho(f"Failed to create NPC {slug!r}: {exc}", fg=typer.colors.RED, err=True)
        engine.dispose()
        sys.exit(1)

    # 3. Write extracted facts to semantic memory. This is where a late
    # failure is possible -- the row exists but canon may be partial.
    # write_fact has deterministic chroma_ids, so re-running seed-npc
    # after fixing whatever broke is safe (duplicate-slug is the only
    # new failure, and that's a recoverable state).
    try:
        emb_cfg = settings.models.embedder
        embedder = OllamaEmbedder(
            base_url=emb_cfg.base_url,
            model=emb_cfg.model,
            dim=emb_cfg.dim,
            batch_size=emb_cfg.batch_size,
            api_key=emb_cfg.api_key,
        )
        store = CampaignMemoryStore.open(data_dir, campaign_slug)
        now = datetime.now(UTC)
        for fact in extract_response.facts:
            memory_semantic.write_fact(
                engine=engine,
                store=store,
                embedder=embedder,
                campaign_slug=campaign_slug,
                source_scene_id=None,  # dossier facts have no origin scene
                source_turn_id=None,
                subject=fact.subject,
                fact_category=fact.fact_category,
                fact_text=fact.fact_text,
                created_at=now,
            )
    finally:
        engine.dispose()

    typer.echo(
        f"Created NPC {slug!r} ({name}, {role}, {pronouns}) "
        f"with {len(extract_response.facts)} canon fact(s)."
    )


@app.command("update-npc")
def update_npc_cmd(
    slug: str = typer.Argument(..., help="Slug of the NPC to update."),
    dossier: str | None = typer.Option(
        None,
        "--dossier",
        help="New dossier prose inline (alternative to --dossier-file).",
    ),
    dossier_file: Path | None = typer.Option(
        None,
        "--dossier-file",
        help="Path to a text file whose contents become the new dossier.",
    ),
    pronouns: str | None = typer.Option(None, "--pronouns", help="Update the NPC's pronouns."),
    model: str | None = typer.Option(None, "--model", help="Update the per-NPC model override."),
    clear_model: bool = typer.Option(
        False, "--clear-model", help="Remove the per-NPC model override (use role default)."
    ),
    temperature: float | None = typer.Option(
        None, "--temperature", help="Update the per-NPC temperature override."
    ),
    clear_temperature: bool = typer.Option(
        False,
        "--clear-temperature",
        help="Remove the per-NPC temperature override (use role default).",
    ),
    replace_canon: bool = typer.Option(
        False,
        "--replace-canon",
        help=(
            "Supersede ALL prior semantic-memory facts about this NPC before "
            "writing the newly-extracted ones. Default: accrete (keep old "
            "facts, add new ones). Use --replace-canon for a full dossier "
            "rewrite where the prior canon should no longer apply."
        ),
    ),
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Update a seeded NPC's dossier, pronouns, or model overrides.

    When `--dossier` or `--dossier-file` is provided, re-runs the dossier
    extractor on the new text and appends the extracted facts to semantic
    memory. The NPC's `personality_notes` is replaced by whatever the
    extractor produces from the new dossier.

    Canon accretes by default: prior dossier facts stay queryable. Use
    `--replace-canon` for a full rewrite that supersedes the prior facts
    so they drop out of queries (their records stay on disk for audit).

    Only pass the flags you want to change. To clear an override back to
    the role default, use `--clear-model` / `--clear-temperature`.
    """
    from datetime import UTC, datetime

    from chrome_and_neon.agents.dossier_extractor import (
        DossierExtractorAgent,
        DossierExtractorProtocolError,
        DossierExtractRequest,
    )
    from chrome_and_neon.config import Settings
    from chrome_and_neon.memory import semantic as memory_semantic
    from chrome_and_neon.memory.store import CampaignMemoryStore
    from chrome_and_neon.openrouter import OpenRouterClient, with_transient_retries
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.state.db import init_db, open_engine
    from chrome_and_neon.state.repo import get_npc_by_slug, update_npc

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    if dossier is not None and dossier_file is not None:
        typer.secho(
            "Pass either --dossier or --dossier-file, not both.",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    new_dossier_text: str | None = None
    if dossier_file is not None:
        new_dossier_text = dossier_file.read_text(encoding="utf-8")
    elif dossier is not None:
        new_dossier_text = dossier

    if replace_canon and new_dossier_text is None:
        typer.secho(
            "--replace-canon requires a new dossier (--dossier / --dossier-file) "
            "so the extractor can produce the replacement facts.",
            fg=typer.colors.RED,
            err=True,
        )
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    campaign_slug = _resolve_campaign_slug(settings, campaign)
    engine = open_engine(data_dir, campaign_slug)
    try:
        init_db(engine)  # idempotent migration apply for legacy campaigns
        existing = get_npc_by_slug(engine, slug)
        if existing is None:
            typer.secho(
                f"No NPC with slug {slug!r} in campaign {campaign_slug!r}.",
                fg=typer.colors.RED,
                err=True,
            )
            sys.exit(1)

        # Run extractor on new dossier (if provided). Do this BEFORE
        # persisting anything so a protocol error leaves the NPC row
        # untouched -- user can retry cleanly.
        extract_response = None
        if new_dossier_text is not None:
            ext_cfg = settings.models.dossier_extractor
            client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
            extractor = DossierExtractorAgent(
                chat_fn=with_transient_retries(client.chat),
                model=ext_cfg.model,
                temperature=ext_cfg.temperature,
                max_tokens=ext_cfg.max_tokens,
            )
            try:
                extract_response = extractor.invoke(
                    DossierExtractRequest(
                        npc_slug=slug,
                        npc_name=existing.name,
                        npc_role=existing.role,
                        pronouns=pronouns or existing.pronouns,
                        dossier_text=new_dossier_text,
                    )
                )
            except DossierExtractorProtocolError as exc:
                typer.secho(
                    f"[dossier extractor protocol error] {exc}. "
                    "NPC row + canon unchanged; re-run update-npc after resolving.",
                    fg=typer.colors.RED,
                    err=True,
                )
                sys.exit(1)

        # Update NPC row.
        try:
            updated = update_npc(
                engine,
                slug=slug,
                dossier_text=new_dossier_text,
                personality_notes=(
                    extract_response.personality_notes if extract_response is not None else None
                ),
                pronouns=pronouns,
                model_override=model,
                temperature_override=temperature,
                clear_model_override=clear_model,
                clear_temperature_override=clear_temperature,
            )
        except ValueError as exc:
            typer.secho(f"Invalid update: {exc}", fg=typer.colors.RED, err=True)
            sys.exit(1)

        fact_count = 0
        superseded_count = 0
        if extract_response is not None:
            emb_cfg = settings.models.embedder
            embedder = OllamaEmbedder(
                base_url=emb_cfg.base_url,
                model=emb_cfg.model,
                dim=emb_cfg.dim,
                batch_size=emb_cfg.batch_size,
                api_key=emb_cfg.api_key,
            )
            store = CampaignMemoryStore.open(data_dir, campaign_slug)
            now = datetime.now(UTC)

            # Gather prior facts BEFORE writing new ones, so we don't
            # self-supersede newly-written facts that happen to dedupe
            # by deterministic chroma_id.
            prior_ids: list[str] = []
            if replace_canon:
                prior_citations = memory_semantic.query_by_subjects([updated.name], store=store)
                prior_ids = [c.chroma_id for c in prior_citations]

            # Write new facts; collect their chroma_ids so we can point
            # the superseded records at the first one.
            new_ids: list[str] = []
            for fact in extract_response.facts:
                new_id = memory_semantic.write_fact(
                    engine=engine,
                    store=store,
                    embedder=embedder,
                    campaign_slug=campaign_slug,
                    source_scene_id=None,
                    source_turn_id=None,
                    subject=fact.subject,
                    fact_category=fact.fact_category,
                    fact_text=fact.fact_text,
                    created_at=now,
                )
                new_ids.append(new_id)
                fact_count += 1

            if replace_canon and prior_ids and new_ids:
                # Supersede every prior fact by the first new one. The
                # pointer is semantic: "these have been replaced by the
                # new canon set; see <new_ids[0]> for the generation."
                # Facts that happened to get the same deterministic id
                # (identical subject + text_hash) are skipped -- they're
                # not actually being replaced.
                new_id_set = set(new_ids)
                target = new_ids[0]
                for pid in prior_ids:
                    if pid in new_id_set:
                        continue
                    memory_semantic.supersede_fact(
                        engine=engine,
                        store=store,
                        old_chroma_id=pid,
                        new_chroma_id=target,
                    )
                    superseded_count += 1
    finally:
        engine.dispose()

    parts = [f"Updated NPC '{updated.slug}' ({updated.name})."]
    if new_dossier_text is not None:
        parts.append(f"Wrote {fact_count} new canon fact(s).")
    if replace_canon:
        parts.append(f"Superseded {superseded_count} prior fact(s).")
    typer.echo(" ".join(parts))


@app.command("list-npcs")
def list_npcs_cmd(
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
    include_retired: bool = typer.Option(
        False,
        "--all",
        help="Include retired NPCs in the listing (retired ones show with [retired] suffix).",
    ),
) -> None:
    """List the NPCs seeded in this campaign, ordered by slug."""
    from chrome_and_neon.config import Settings
    from chrome_and_neon.state.db import open_engine
    from chrome_and_neon.state.repo import list_npcs

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    campaign_slug = _resolve_campaign_slug(settings, campaign)
    engine = open_engine(data_dir, campaign_slug)
    try:
        from chrome_and_neon.state.db import init_db

        init_db(engine)  # idempotent; applies additive migrations to legacy campaigns
        npcs = list_npcs(engine, include_retired=include_retired)
    finally:
        engine.dispose()

    if not npcs:
        typer.echo("No NPCs seeded yet. Use `seed-npc <slug> --name ... --role ...`.")
        return
    for npc in npcs:
        suffix = " [retired]" if npc.retired_at is not None else ""
        typer.echo(f"  {npc.slug:<20} {npc.name:<30} {npc.role}{suffix}")


@app.command("retire-npc")
def retire_npc_cmd(
    slug: str = typer.Argument(..., help="NPC slug to retire."),
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Soft-delete an NPC (death, exit-from-play, disappearance).

    Retired NPCs stop appearing in the DM's AVAILABLE NAMED NPCs block,
    so the DM can't delegate lines to them. Their canonical facts stay
    in semantic memory -- future narration can still reference them in
    past tense. Use `unretire-npc` to reverse.
    """
    from chrome_and_neon.config import Settings
    from chrome_and_neon.state.db import open_engine
    from chrome_and_neon.state.repo import retire_npc

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    campaign_slug = _resolve_campaign_slug(settings, campaign)
    engine = open_engine(data_dir, campaign_slug)
    try:
        from chrome_and_neon.state.db import init_db

        init_db(engine)  # idempotent migration apply
        try:
            npc = retire_npc(engine, slug)
        except ValueError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            sys.exit(1)
    finally:
        engine.dispose()

    typer.echo(f"Retired NPC '{npc.slug}' ({npc.name}). Canon facts preserved.")


@app.command("unretire-npc")
def unretire_npc_cmd(
    slug: str = typer.Argument(..., help="NPC slug to unretire."),
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Restore a retired NPC to active play (retcon, resurrection, clone, etc.)."""
    from chrome_and_neon.config import Settings
    from chrome_and_neon.state.db import open_engine
    from chrome_and_neon.state.repo import unretire_npc

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    campaign_slug = _resolve_campaign_slug(settings, campaign)
    engine = open_engine(data_dir, campaign_slug)
    try:
        from chrome_and_neon.state.db import init_db

        init_db(engine)  # idempotent migration apply
        try:
            npc = unretire_npc(engine, slug)
        except ValueError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            sys.exit(1)
    finally:
        engine.dispose()

    typer.echo(f"Unretired NPC '{npc.slug}' ({npc.name}). Back in play.")


@app.command("list-campaigns")
def list_campaigns_cmd() -> None:
    """List all campaigns in the data dir. `*` marks the active one."""
    from chrome_and_neon.config import Settings
    from chrome_and_neon.state.db import get_active_slug
    from chrome_and_neon.state.repo import list_campaigns

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    infos = list_campaigns(data_dir)
    if not infos:
        typer.echo("No campaigns yet. Use `new-campaign <name>` to create one.")
        return

    active = get_active_slug(data_dir)
    for info in infos:
        marker = "*" if info.slug == active else " "
        typer.echo(f"{marker} {info.slug:<30} {info.name}")


@app.command()
def narrate(
    scene: str = typer.Argument(..., help="Objective scene description for the DM."),
    player: str | None = typer.Option(
        None, "--player", "-p", help="Optional player input / dialogue this turn."
    ),
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Run one DM narration turn through the validator + retry loop, persist on pass."""
    from chrome_and_neon.agents.dm import DMAgent, DMRequest
    from chrome_and_neon.agents.npc import build_npc_agent
    from chrome_and_neon.agents.summarizer import SummarizerProtocolError
    from chrome_and_neon.agents.validator import ValidatorAgent, ValidatorProtocolError
    from chrome_and_neon.config import Settings
    from chrome_and_neon.memory import episodic as memory_episodic
    from chrome_and_neon.memory import semantic as memory_semantic
    from chrome_and_neon.memory.query import MemoryCitation
    from chrome_and_neon.openrouter import OpenRouterClient, with_transient_retries
    from chrome_and_neon.orchestrator import (
        ValidatorExhaustedError,
        run_dm_turn,
    )
    from chrome_and_neon.rag.query import Citation
    from chrome_and_neon.rag.query import query as rag_query_impl
    from chrome_and_neon.rag.store import RulebookStore
    from chrome_and_neon.state.models import NPC
    from chrome_and_neon.state.repo import ensure_open_session_and_scene, get_npc_by_slug
    from chrome_and_neon.tracing import TraceWriter

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        typer.echo("Make sure `.env` has OPENROUTER_API_KEY set.", err=True)
        sys.exit(1)

    _init_observability(settings)

    data_dir = settings.env.chrome_neon_data_dir
    slug = _resolve_campaign_slug(settings, campaign)

    # Shared engine + memory store + embedder + summarizer setup.
    engine, memory_store, embedder, summarizer_agent = _build_memory_stack(settings, data_dir, slug)

    # DM + validator agents are narrate-only; not part of the shared stack.
    client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
    dm_cfg = settings.models.dm
    val_cfg = settings.models.validator
    dm_chat = with_transient_retries(client.chat)
    val_chat = with_transient_retries(client.chat)

    dm_agent = DMAgent(
        chat_fn=dm_chat,
        model=dm_cfg.model,
        temperature=dm_cfg.temperature,
        max_tokens=dm_cfg.max_tokens,
    )
    validator_agent = ValidatorAgent(
        chat_fn=val_chat,
        model=val_cfg.model,
        temperature=val_cfg.temperature,
        max_tokens=val_cfg.max_tokens,
    )

    # Expose the RAG query closure at module scope so tests can monkeypatch it.
    # Only build and set the real closure if it hasn't been pre-patched by a test.
    if globals()["_rag_query_fn"] is None:
        store = RulebookStore.open(data_dir)

        def _real_rag_query_fn(text: str, *, chunk_types: list[str], top_k: int) -> list[Citation]:
            return rag_query_impl(
                text,
                chunk_types=chunk_types,  # type: ignore[arg-type]
                top_k=top_k,
                book=None,
                embedder=embedder,
                store=store,
            )

        globals()["_rag_query_fn"] = _real_rag_query_fn

    rag_fn = globals()["_rag_query_fn"]

    # Memory-query closure — same monkeypatch pattern as RAG so tests can
    # swap in a spy without reaching into Chroma.
    if globals()["_memory_query_fn"] is None:

        def _real_memory_query_fn(
            text: str, *, top_k: int
        ) -> tuple[list[MemoryCitation], list[MemoryCitation]]:
            episodic_hits = memory_episodic.query(
                text, top_k=top_k, embedder=embedder, store=memory_store
            )
            semantic_hits = memory_semantic.query(
                text, top_k=top_k, embedder=embedder, store=memory_store
            )
            return episodic_hits, semantic_hits

        globals()["_memory_query_fn"] = _real_memory_query_fn

    memory_fn = globals()["_memory_query_fn"]

    # M7 H16: per-NPC agent factory closure. The NPCAgent is built fresh
    # per delegation (after the DM has named the slug) so per-NPC model /
    # temperature overrides resolve correctly against [roles.npc].
    npc_cfg = settings.models.npc
    npc_chat = with_transient_retries(client.chat)

    def _npc_agent_factory(npc: NPC):
        return build_npc_agent(npc=npc, chat_fn=npc_chat, role_defaults=npc_cfg)

    try:
        session_id, scene_id = ensure_open_session_and_scene(engine)

        # Tracing: one JSONL per narrate call under the campaign's traces
        # dir. `chrome_neon_trace_enabled` (env var, default true) gates it.
        # Disabled mode creates no file and every event method is a no-op.
        trace_enabled = _bool_env("chrome_neon_trace_enabled", default=True)
        trace_path = _new_trace_path(data_dir, slug) if trace_enabled else None
        config_snapshot: dict[str, object] = {
            "dm_model": dm_cfg.model,
            "npc_model": npc_cfg.model,
            "validator_model": val_cfg.model,
            "summarizer_model": settings.models.summarizer.model,
            "embedder_model": settings.models.embedder.model,
            "max_retries": settings.campaign.validator.max_retries,
            "summarize_threshold": settings.campaign.memory.summarize_scene_after_tokens,
        }
        try:
            with TraceWriter(
                path=trace_path,
                turn_id=0,  # real turn_id assigned after record_turn; trace name is time-based
                scene_id=scene_id,
                session_id=session_id,
                campaign_slug=slug,
                player_input=player,
                scene_description=scene,
                config_snapshot=config_snapshot,
            ) as trace:
                result = run_dm_turn(
                    request=DMRequest(scene_description=scene, player_input=player),
                    dm_agent=dm_agent,
                    validator_agent=validator_agent,
                    rag_query=rag_fn,
                    engine=engine,
                    scene_id=scene_id,
                    session_id=session_id,
                    campaign_slug=slug,
                    max_retries=settings.campaign.validator.max_retries,
                    memory_query=memory_fn,
                    summarizer_agent=summarizer_agent,
                    memory_store=memory_store,
                    embedder=embedder,
                    summarize_threshold=settings.campaign.memory.summarize_scene_after_tokens,
                    memory_top_k=settings.campaign.rag.top_k,
                    npc_agent_factory=_npc_agent_factory,
                    trace=trace,
                    npc_context_limit=settings.campaign.npc.context_limit,
                )
        except ValidatorExhaustedError as exc:
            cite = ""
            if exc.last_fail.citation is not None:
                c = exc.last_fail.citation
                cite = f" [{c.book} p. {c.page} §{c.section}]"
            typer.secho(
                f"[validator exhausted after {exc.attempt_count} attempts] "
                f"{exc.last_fail.category}: {exc.last_fail.reason}{cite}",
                fg=typer.colors.RED,
                err=True,
            )
            sys.exit(1)
        except ValidatorProtocolError as exc:
            typer.secho(
                f"[validator protocol error] {exc}. "
                "The validator returned malformed JSON - check model/prompt config.",
                fg=typer.colors.RED,
                err=True,
            )
            sys.exit(1)
        except SummarizerProtocolError as exc:
            typer.secho(
                f"[summarizer protocol error] {exc}. "
                "The summarizer returned malformed JSON - check model/prompt config. "
                "The DM turn was persisted before this error; inspect DB state.",
                fg=typer.colors.RED,
                err=True,
            )
            sys.exit(1)
        # M7 H16: resolve NPC display names BEFORE disposing the engine.
        # Empty dict when no delegations happened.
        npc_display_names: dict[str, str] = {}
        for npc_turn in result.npc_turns:
            row = get_npc_by_slug(engine, npc_turn.speaker_npc_slug)
            if row is not None:
                npc_display_names[npc_turn.speaker_npc_slug] = row.name
    finally:
        engine.dispose()

    typer.echo(result.narration)
    # Render each NPC-delegated line in the order the DM emitted. Name prefix
    # (not slug) to match how a human GM would read a line aloud.
    for npc_turn in result.npc_turns:
        display = npc_display_names.get(npc_turn.speaker_npc_slug, npc_turn.speaker_npc_slug)
        typer.echo(f"{display}: {npc_turn.dialog}")
        if npc_turn.stage_direction:
            typer.echo(f"({npc_turn.stage_direction})")


@app.command("end-scene")
def end_scene(
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Close the currently-open scene after flushing pending summarization."""
    from chrome_and_neon.agents.summarizer import SummarizerProtocolError
    from chrome_and_neon.config import Settings
    from chrome_and_neon.orchestrator import maybe_summarize_scene
    from chrome_and_neon.state.repo import close_open_scene, find_open_session_and_scene, get_scene

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        typer.echo("Make sure `.env` has OPENROUTER_API_KEY set.", err=True)
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    slug = _resolve_campaign_slug(settings, campaign)

    engine, memory_store, embedder, summarizer_agent = _build_memory_stack(settings, data_dir, slug)
    try:
        session_id, scene_id = find_open_session_and_scene(engine)
        if scene_id is None:
            typer.echo("No open scene to end.")
            return
        assert session_id is not None  # scene_id is not None implies session_id is not None

        # Force-flush any unsummarized turns via threshold=0. Fetch the real
        # scene description/title — it's both the semantic-candidate retrieval
        # seed inside maybe_summarize_scene AND the summarizer's prompt
        # context. A placeholder string wastes both.
        scene = get_scene(engine, scene_id)
        scene_description = _scene_seed(scene)
        try:
            report = maybe_summarize_scene(
                engine=engine,
                memory_store=memory_store,
                embedder=embedder,
                summarizer_agent=summarizer_agent,
                campaign_slug=slug,
                session_id=session_id,
                scene_id=scene_id,
                scene_description=scene_description,
                threshold=0,
            )
        except SummarizerProtocolError as exc:
            typer.secho(
                f"[summarizer protocol error] {exc}. "
                "The summarizer returned malformed JSON - check model/prompt config. "
                "The scene was NOT closed; fix the summarizer and re-run end-scene.",
                fg=typer.colors.RED,
                err=True,
            )
            sys.exit(1)

        closed_id = close_open_scene(engine)
        if report is not None:
            typer.echo(
                f"Scene {closed_id} closed. Summarizer wrote "
                f"{report.episodic_written} episodic, "
                f"{report.semantic_written} semantic, "
                f"{report.npc_written} npc records."
            )
        else:
            typer.echo(f"Scene {closed_id} closed. No unsummarized turns to flush.")
    finally:
        engine.dispose()


@app.command("end-session")
def end_session(
    campaign: str | None = typer.Option(
        None, "--campaign", help="Campaign slug; defaults to the active campaign."
    ),
) -> None:
    """Close the currently-open session (and any open scene first).

    If `session.consolidate_on_end` is True (default), any open scene is
    flushed through the summarizer before being closed. With it False,
    scene+session are closed without running the summarizer — pending
    turns stay unsummarized.
    """
    from chrome_and_neon.agents.summarizer import SummarizerProtocolError
    from chrome_and_neon.config import Settings
    from chrome_and_neon.orchestrator import maybe_summarize_scene
    from chrome_and_neon.state.repo import (
        close_open_scene,
        close_open_session,
        find_open_session_and_scene,
        get_scene,
    )

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        typer.echo("Make sure `.env` has OPENROUTER_API_KEY set.", err=True)
        sys.exit(1)

    data_dir = settings.env.chrome_neon_data_dir
    slug = _resolve_campaign_slug(settings, campaign)

    engine, memory_store, embedder, summarizer_agent = _build_memory_stack(settings, data_dir, slug)
    try:
        session_id, scene_id = find_open_session_and_scene(engine)
        if session_id is None:
            typer.echo("No open session to end.")
            return

        # If a scene is open, flush (optionally) and close it BEFORE the session
        # so the partial unique index on scene(session_id) WHERE ended_at IS NULL
        # stays valid at every step.
        if scene_id is not None:
            if settings.campaign.session.consolidate_on_end:
                scene = get_scene(engine, scene_id)
                scene_description = _scene_seed(scene)
                try:
                    maybe_summarize_scene(
                        engine=engine,
                        memory_store=memory_store,
                        embedder=embedder,
                        summarizer_agent=summarizer_agent,
                        campaign_slug=slug,
                        session_id=session_id,
                        scene_id=scene_id,
                        scene_description=scene_description,
                        threshold=0,
                    )
                except SummarizerProtocolError as exc:
                    typer.secho(
                        f"[summarizer protocol error] {exc}. "
                        "The summarizer returned malformed JSON - check model/prompt config. "
                        "The session was NOT closed; fix the summarizer and re-run end-session.",
                        fg=typer.colors.RED,
                        err=True,
                    )
                    sys.exit(1)
            close_open_scene(engine)

        closed_session_id = close_open_session(engine)
        typer.echo(f"Session {closed_session_id} closed.")
    finally:
        engine.dispose()


def _bool_env(name: str, default: bool) -> bool:
    """Parse a boolean env var (1/0, true/false, yes/no). Case-insensitive."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _init_observability(settings: Settings) -> None:
    """Install logging handlers on process start. Reads the existing
    `chrome_neon_log_level` env var for the root level, writes JSONL logs
    to `<data_dir>/logs/chrome_neon.log`. Idempotent -- safe for tests
    that invoke the CLI multiple times in one process."""
    from chrome_and_neon.logging_setup import setup_logging

    data_dir = settings.env.chrome_neon_data_dir
    log_file = data_dir / "logs" / "chrome_neon.log"
    setup_logging(
        level=settings.env.chrome_neon_log_level,
        log_file=log_file,
        console=True,
    )


def _traces_dir(data_dir: Path, slug: str) -> Path:
    """Where per-turn JSONL traces land for this campaign."""
    return data_dir / "campaigns" / slug / "traces"


def _new_trace_path(data_dir: Path, slug: str) -> Path:
    """Return a fresh, unique per-turn trace filename.

    Format: `<UTC ISO timestamp compact>_<8-char uuid>.jsonl`. Timestamp
    prefix keeps the directory sortable by time; uuid suffix prevents
    collision when multiple turns land in the same second.
    """
    dir_ = _traces_dir(data_dir, slug)
    dir_.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S")
    return dir_ / f"{stamp}_{uuid.uuid4().hex[:8]}.jsonl"


def main() -> None:
    app()


if __name__ == "__main__":
    main()
