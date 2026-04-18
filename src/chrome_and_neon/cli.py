"""Command-line entry point."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="chrome-and-neon",
    help="Single-player Cyberpunk RED TRPG engine.",
    no_args_is_help=False,
)


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        typer.echo("chrome-and-neon: M0 scaffold. TUI lands in M9.")


@app.command()
def ingest(pdf: str, book: str = typer.Option(..., help="Label preserved in chunk metadata.")) -> None:
    """Ingest a rulebook PDF into the RAG store. (Stub — implemented in M4.)"""
    typer.echo(f"[M4 stub] would ingest {pdf!r} as {book!r}")


@app.command("new-campaign")
def new_campaign(name: str) -> None:
    """Create a new campaign. (Stub — implemented in M3.)"""
    typer.echo(f"[M3 stub] would create campaign {name!r}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
