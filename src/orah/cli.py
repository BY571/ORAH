"""ORAH command line. Later tasks add commands to `app`."""

import os
import signal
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


@app.command()
def mcp(config: Path | None = ConfigOpt) -> None:
    """Serve ORAH's tools to an MCP client over stdio (e.g. `claude mcp add orah -- orah mcp`)."""
    from orah import paths
    from orah.config import ConfigError, load_config
    from orah.library import Library
    from orah.mcp_server import build_server, finish_run, log, run_stdio
    from orah.sdk import Cameras, Robot
    from orah.session import CodeSession
    from orah.tools import ToolContext

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        log(f"config error: {exc}")
        raise typer.Exit(1) from None
    url = f"http://{cfg.daemon.host if cfg.daemon.host not in ('0.0.0.0', '::', '') else '127.0.0.1'}:{cfg.daemon.port}"
    drop_env = {a.key_env for a in cfg.agents.values() if a.key_env}
    session = CodeSession(url, None, drop_env=drop_env)
    try:
        session.start()
    except Exception as exc:  # noqa: BLE001 - the server still serves the other tools
        log(f"code session failed to start: {exc}")
    ctx = ToolContext(
        Robot(url, client="mcp"), Cameras(url, client="mcp"), session,
        Library(paths.library_dir()), cfg, None,
    )
    def cleanup() -> None:
        finish_run(ctx)  # also shuts the session down

    def on_sigterm(*_) -> None:
        # raising SystemExit here would hang in asyncio's executor shutdown (a thread is
        # blocked reading stdin), so clean up right here and exit hard
        cleanup()
        os._exit(0)

    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        run_stdio(build_server(ctx))
    finally:
        cleanup()
