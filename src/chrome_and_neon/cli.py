"""Command-line entry point."""

from __future__ import annotations

import sys

import typer

app = typer.Typer(
    name="chrome-and-neon",
    help="Single-player Cyberpunk RED TRPG engine.",
    no_args_is_help=False,
)


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        typer.echo("chrome-and-neon: use --help to see commands. TUI lands in M9.")


@app.command()
def ingest(
    pdf: str,
    book: str = typer.Option(..., help="Label preserved in chunk metadata."),
) -> None:
    """Ingest a rulebook PDF into the RAG store. (Stub — implemented in M4.)"""
    typer.echo(f"[M4 stub] would ingest {pdf!r} as {book!r}")


@app.command("new-campaign")
def new_campaign(name: str) -> None:
    """Create a new campaign. (Stub — implemented in M3.)"""
    typer.echo(f"[M3 stub] would create campaign {name!r}")


@app.command()
def narrate(
    scene: str = typer.Argument(..., help="Objective scene description for the DM."),
    player: str | None = typer.Option(
        None, "--player", "-p", help="Optional player input / dialogue this turn."
    ),
) -> None:
    """Run one DM narration turn against OpenRouter.

    Needs OPENROUTER_API_KEY in `.env`. Uses the model configured for the DM role
    in `config/models.toml`.
    """
    from chrome_and_neon.agents.dm import DMAgent, DMRequest
    from chrome_and_neon.config import Settings
    from chrome_and_neon.openrouter import OpenRouterClient

    try:
        settings = Settings.load()
    except Exception as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        typer.echo("Make sure `.env` has OPENROUTER_API_KEY set.", err=True)
        sys.exit(1)

    client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
    dm_cfg = settings.models.dm
    agent = DMAgent(
        chat_fn=client.chat,
        model=dm_cfg.model,
        temperature=dm_cfg.temperature,
        max_tokens=dm_cfg.max_tokens,
    )
    result = agent.invoke(DMRequest(scene_description=scene, player_input=player))
    typer.echo(result.narration)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
