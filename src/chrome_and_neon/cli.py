"""Command-line entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import typer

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
    from chrome_and_neon.agents.summarizer import SummarizerAgent, SummarizerProtocolError
    from chrome_and_neon.agents.validator import ValidatorAgent, ValidatorProtocolError
    from chrome_and_neon.config import Settings
    from chrome_and_neon.memory import episodic as memory_episodic
    from chrome_and_neon.memory import semantic as memory_semantic
    from chrome_and_neon.memory.query import MemoryCitation
    from chrome_and_neon.memory.store import CampaignMemoryStore
    from chrome_and_neon.openrouter import OpenRouterClient, with_transient_retries
    from chrome_and_neon.orchestrator import (
        ValidatorExhaustedError,
        run_dm_turn,
    )
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.rag.query import Citation
    from chrome_and_neon.rag.query import query as rag_query_impl
    from chrome_and_neon.rag.store import RulebookStore
    from chrome_and_neon.state.db import get_active_slug, open_engine
    from chrome_and_neon.state.repo import ensure_open_session_and_scene

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        typer.echo("Make sure `.env` has OPENROUTER_API_KEY set.", err=True)
        sys.exit(1)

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

    client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
    dm_cfg = settings.models.dm
    val_cfg = settings.models.validator
    summ_cfg = settings.models.summarizer

    dm_chat = with_transient_retries(client.chat)
    val_chat = with_transient_retries(client.chat)
    summ_chat = with_transient_retries(client.chat)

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
    summarizer_agent = SummarizerAgent(
        chat_fn=summ_chat,
        model=summ_cfg.model,
        temperature=summ_cfg.temperature,
        max_tokens=summ_cfg.max_tokens,
    )

    # Build the embedder ONCE — shared by RAG and memory. Both closures
    # and the post-pass summarizer call all reuse this instance.
    emb_cfg = settings.models.embedder
    embedder = OllamaEmbedder(
        base_url=emb_cfg.base_url,
        model=emb_cfg.model,
        dim=emb_cfg.dim,
        batch_size=emb_cfg.batch_size,
        api_key=emb_cfg.api_key,
    )

    # Per-campaign memory store (three Chroma collections under
    # data/campaigns/<slug>/chroma/). Lazily builds collections on open.
    memory_store = CampaignMemoryStore.open(data_dir, slug)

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

    engine = open_engine(data_dir, slug)
    try:
        session_id, scene_id = ensure_open_session_and_scene(engine)
        try:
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
    finally:
        engine.dispose()

    typer.echo(result.narration)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
