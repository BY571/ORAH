"""ORAH command line. Later tasks add commands to `app`."""

from pathlib import Path

import typer

from orah import __version__

app = typer.Typer(help="ORAH: LLM agents controlling an SO-101 arm.", no_args_is_help=True)


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show version and exit."
    ),
) -> None:
    pass


ConfigOpt = typer.Option(None, "--config", help="Config file (default: ORAH_CONFIG or the user config dir).")


@app.command()
def setup(config: Path | None = ConfigOpt) -> None:
    """Interactive first-time setup: arm, cameras, calibration, workspace box."""
    from orah import setup_wizard

    try:
        setup_wizard.run(config_path=config)
    except (KeyboardInterrupt, EOFError):
        typer.echo("\nsetup cancelled, nothing written")
        raise typer.Exit(1) from None
    except SystemExit as exc:
        typer.echo(str(exc.code))
        raise typer.Exit(1) from None


@app.command()
def doctor(config: Path | None = ConfigOpt) -> None:
    """Check config, arm, cameras, calibration and agents. Never moves the arm."""
    from orah import doctor as doctor_mod
    from orah.config import ConfigError, load_config

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(doctor_mod.format_table([doctor_mod.Check("config valid", False, str(exc))]))
        raise typer.Exit(1) from None
    checks = doctor_mod.run_checks(cfg)
    typer.echo(doctor_mod.format_table(checks))
    if doctor_mod.failed(checks):
        raise typer.Exit(1)
