"""ORAH command line. Later tasks add commands to `app`."""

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
