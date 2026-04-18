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
