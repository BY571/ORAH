"""ORAH command line. Later tasks add commands to `app`."""

import os
import re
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
    from orah.envfile import load_env

    load_env()  # API keys from .env files; exported variables win


def parse_tokens(value: str | None) -> int | None:
    """'10M', '500k', '2000000' or none/0 (no limit) -> tokens."""
    if value is None or value.strip().lower() in ("", "0", "none", "off"):
        return None
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([kKmMgG]?)\s*", value)
    if not m:
        raise typer.BadParameter(f"{value!r}: use a number like 500k, 10M or 2000000")
    n = float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()]
    return int(n) or None


def turn_limits(max_steps: int | None, explore_steps: int | None,
                budget: int | None) -> tuple[int, int]:
    """(inference, explore) turn limits. Unset ones are 40 and 80, or off with a token limit,
    so tokens are the only budget of a benchmark run."""
    from orah.agent.loop import NO_TURN_LIMIT

    off = budget is not None
    return (max_steps if max_steps is not None else (NO_TURN_LIMIT if off else 40),
            explore_steps if explore_steps is not None else (NO_TURN_LIMIT if off else 80))


MaxStepsOpt = typer.Option(None, "--max-steps",
                           help="Model turns per inference attempt (default 40; off with "
                                "--max-tokens).")
ExploreStepsOpt = typer.Option(None, "--explore-steps",
                               help="Model turns per explore segment; at the limit the operator "
                                    "grants more or ends (default 80; off with --max-tokens).")

MaxTokensOpt = typer.Option(None, "--max-tokens",
                            help="Token limit for the whole run (input + output), e.g. 10M; the "
                                 "run ends as not solved when it is reached. Default: none.")

ConfigOpt = typer.Option(None, "--config", help="Config file (default: ORAH_CONFIG or the user config dir).")


@app.command()
def setup(config: Path | None = ConfigOpt) -> None:
    """Interactive first-time setup: arm, cameras, calibration, workspace, model."""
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


model_app = typer.Typer(help="List, pick and check the models agents use.", no_args_is_help=True)
app.add_typer(model_app, name="model")
library_app = typer.Typer(help="List and load saved libraries (skills, notes and the last "
                               "plan).", no_args_is_help=True)
app.add_typer(library_app, name="library")


@library_app.command("list")
def library_list() -> None:
    """The current library and the archived ones, newest first."""
    from orah.library import list_libraries

    rows = list_libraries()
    if not rows:
        typer.echo("no libraries yet")
        return
    typer.echo(f"{'folder':28} {'name':20} {'skills':>6} {'notes':>6}  plan")
    for r in rows:
        typer.echo(f"{r['folder']:28} {r['name'] or '-':20} {r['skills']:>6} {r['notes']:>6}  "
                   f"{'yes' if r['plan'] else 'no'}")


@library_app.command("load")
def library_load(which: str = typer.Argument(..., help="An archive's name or folder.")) -> None:
    """Make an archived library the current one (the current one is archived first; the
    archive is copied, not moved). Stop `orah run` first."""
    from orah.library import load_library

    try:
        load_library(which, say=typer.echo)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None


@model_app.command("list")
def model_list_cmd(config: Path | None = ConfigOpt) -> None:
    """The agents you can run, and whether each has its key."""
    from orah.config import ConfigError, load_config

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}")
        raise typer.Exit(1) from None
    width = max(len(n) for n in cfg.agents)
    for name, a in cfg.agents.items():
        if a.kind == "local":
            state = f"local, {a.endpoint}"
        elif os.environ.get(a.key_env or ""):
            state = f"{a.key_env} set"
        else:
            state = f"no key: add {a.key_env} to .env (see .env.example)"
        mark = "*" if name == cfg.default_agent else " "
        typer.echo(f"{mark} {name:<{width}}  {a.model:<28} {state}")
    typer.echo("* default; pick another per run in the dashboard or with --agent NAME")


def set_default_agent(path: Path, name: str) -> None:
    """Rewrite the default_agent line of the config file, keeping everything else as is."""
    text = path.read_text(encoding="utf-8")
    line = f"default_agent: {name}"
    new, n = re.subn(r"(?m)^default_agent:.*$", line, text)
    path.write_text(new if n else text.rstrip("\n") + "\n" + line + "\n", encoding="utf-8")


@model_app.command("use")
def model_use_cmd(
    agent: str = typer.Argument(..., help="Agent to make the default."),
    config: Path | None = ConfigOpt,
) -> None:
    """Make an agent the default for `orah run` (the dashboard can still pick another)."""
    from orah import paths
    from orah.config import ConfigError, load_config

    path = Path(config) if config is not None else paths.config_path()
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}")
        raise typer.Exit(1) from None
    if agent not in cfg.agents:
        typer.echo(f"unknown agent {agent!r}; configured: {', '.join(cfg.agents)}")
        raise typer.Exit(2)
    set_default_agent(path, agent)
    load_config(path)  # still valid
    typer.echo(f"default agent: {agent} ({cfg.agents[agent].model})")


@model_app.command("check")
def model_check_cmd(
    agent: str | None = typer.Argument(None, help="Agent from the config (default: default_agent)."),
    config: Path | None = ConfigOpt,
) -> None:
    """List models, chat, call a tool and read an image: what ORAH needs from a model."""
    from orah import model_check
    from orah.config import ConfigError, load_config

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}")
        raise typer.Exit(1) from None
    agent = agent or cfg.default_agent
    if agent not in cfg.agents:
        typer.echo(f"unknown agent {agent!r}; configured: {', '.join(cfg.agents)}")
        raise typer.Exit(2)
    a = cfg.agents[agent]
    typer.echo(f"agent {agent}: {a.model} via {a.endpoint or a.provider}")
    results = model_check.run_checks(agent, a)
    typer.echo(model_check.format_results(results))
    if not all(r.ok for r in results):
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


def _daemon_url(config: Path | None) -> str | None:
    """orahd URL from --config, or None to let the SDK resolve it (ORAH_URL, user config)."""
    if config is None:
        return None
    from orah.config import ConfigError, load_config

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}")
        raise typer.Exit(1) from None
    host = cfg.daemon.host if cfg.daemon.host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    return f"http://{host}:{cfg.daemon.port}"


def _operator(action: str, config: Path | None) -> None:
    from orah.sdk import OrahError, Robot

    with Robot(_daemon_url(config), client="cli") as robot:
        try:
            getattr(robot, action)()
        except OrahError as exc:
            typer.echo(str(exc))
            raise typer.Exit(1) from None


@app.command()
def stop(config: Path | None = ConfigOpt) -> None:
    """Halt the arm now; it holds with torque on until `orah resume`."""
    _operator("stop", config)
    typer.echo("stopped: the arm holds; run `orah resume` to allow moves again")


@app.command()
def resume(config: Path | None = ConfigOpt) -> None:
    """Clear a stop (operator only) so moves are accepted again."""
    _operator("resume", config)
    typer.echo("resumed")


@app.command()
def relax(config: Path | None = ConfigOpt) -> None:
    """Disable torque: the arm goes limp. Support it by hand first."""
    _operator("relax", config)
    typer.echo("relaxed: torque off")


def _print_event(ev) -> None:
    d = ev.data
    if ev.kind == "phase":
        line = f"\n== {d['phase']} =="
        if d["phase"] == "done":
            line += f" solved: {d.get('solved')}, {d.get('note', '')}"
        typer.echo(line)
    elif ev.kind == "assistant_text":
        typer.echo(d["text"])
    elif ev.kind == "tool_call":
        args = d.get("args") or {}
        code = args.get("code") if isinstance(args, dict) else None
        typer.echo(f"> {d['name']}" + (f"\n{code}" if code else f" {args}" if args else ""))
    elif ev.kind == "tool_result":
        text = d.get("text", "")
        typer.echo("  " + (text if len(text) < 600 else text[:600] + " ...").replace("\n", "\n  "))
    elif ev.kind == "timer":
        typer.echo(f"[explore {d['explore_s']:.1f} s, inference {d['inference_s']:.1f} s]")
    elif ev.kind == "verdict":
        v = d.get("verdict", {})
        typer.echo(f"verdict, attempt {d.get('attempt')}: solved {v.get('solved')} "
                   f"({v.get('note') or v.get('reasons') or ''})")
    elif ev.kind == "error":
        typer.echo(f"! {d.get('message')}")


@app.command(name="task")
def task_cmd(
    task: str = typer.Argument(..., help="Task text, or a preset name such as `baseline`."),
    agent: str | None = typer.Option(None, "--agent", help="Agent from the config (default: default_agent)."),
    judge: str = typer.Option("human", "--judge", help="human, critic or both."),
    critic_agent: str | None = typer.Option(None, "--critic-agent", help="Agent used as critic (default: the actor)."),
    max_steps: int | None = MaxStepsOpt,
    explore_steps: int | None = ExploreStepsOpt,
    max_tokens: str | None = MaxTokensOpt,
    config: Path | None = ConfigOpt,
) -> None:
    """Run one task in the terminal, without the dashboard (for development)."""
    try:
        budget = parse_tokens(max_tokens)
    except typer.BadParameter as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from None
    max_steps, explore_steps = turn_limits(max_steps, explore_steps, budget)
    from orah import paths
    from orah.agent.engine import RunEngine, RunRefused, TerminalGate, drop_env_for
    from orah.agent.tasks import resolve_task
    from orah.config import ConfigError, load_config
    from orah.library import Library
    from orah.models import ModelError, make_model
    from orah.sdk import Cameras, OrahError, Robot
    from orah.session import CodeSession
    from orah.tools import ToolContext, build_tools

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}")
        raise typer.Exit(1) from None
    if judge not in ("human", "critic", "both"):
        typer.echo("--judge must be human, critic or both")
        raise typer.Exit(2)
    agent = agent or cfg.default_agent
    for name in filter(None, (agent, critic_agent)):
        if name not in cfg.agents:
            typer.echo(f"unknown agent {name!r}; configured: {', '.join(cfg.agents)}")
            raise typer.Exit(2)
    try:
        task_text = resolve_task(task)
        model = make_model(cfg.agents[agent], name=agent)
        critic = make_model(cfg.agents[critic_agent], name=critic_agent) if critic_agent else None
    except (ValueError, ModelError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None
    host = cfg.daemon.host if cfg.daemon.host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    url = f"http://{host}:{cfg.daemon.port}"
    from orah.launcher import ensure_orahd, stop_orahd

    try:
        daemon = ensure_orahd(url, config, say=typer.echo)
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None
    robot, cams = Robot(url, client="agent"), Cameras(url, client="agent")
    library = Library(paths.library_dir())
    session = CodeSession(url, None, drop_env=drop_env_for(cfg))
    engine = None
    try:
        session.start()

        def tools_factory(run_id: str):
            return build_tools(ToolContext(robot, cams, session, library, cfg, run_id))

        engine = RunEngine(cfg, model, critic, tools_factory, session, robot, cams, library,
                           TerminalGate(), judge, _print_event, max_steps,
                           explore_steps=explore_steps, agent_name=agent,
                           max_tokens=budget)
        typer.echo(f"task: {task_text}")
        result = engine.run(task_text)
    except KeyboardInterrupt:
        typer.echo("\ninterrupted: arm stopped, run ended")
        raise typer.Exit(130) from None
    except (RunRefused, OrahError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None
    except Exception as exc:  # noqa: BLE001 - model or kernel failure: one line, no traceback
        folder = getattr(engine, "folder", None) if engine and engine.run_id else None
        typer.echo(f"run failed: {type(exc).__name__}: {exc}"
                   + (f"\nfolder: {folder}" if folder else ""))
        raise typer.Exit(1) from None
    finally:
        session.shutdown()
        robot.close()
        cams.close()
        stop_orahd(daemon)
    attempts = ", ".join(f"{a.inference_s:.1f} s {'solved' if a.verdict.get('solved') else 'not solved'}"
                         for a in result.attempts) or "none"
    first = "-" if result.first_request_s is None else f"{result.first_request_s:.1f} s"
    typer.echo(f"\nrun {result.run_id}: solved {result.solved}; explore {result.explore_s:.1f} s, "
               f"first request {first}; attempts: {attempts}\nfolder: {result.folder}")


@app.command()
def dashboard(
    agent: str | None = typer.Option(None, "--agent", help="Agent from the config (default: default_agent)."),
    critic_agent: str | None = typer.Option(None, "--critic-agent", help="Agent used as critic (default: the actor)."),
    max_steps: int | None = MaxStepsOpt,
    explore_steps: int | None = ExploreStepsOpt,
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8766, "--port", help="Bind port."),
    max_tokens: str | None = MaxTokensOpt,
    config: Path | None = ConfigOpt,
) -> None:
    """Dashboard only (for development): `orah run` is the usual way in."""
    try:
        budget = parse_tokens(max_tokens)
    except typer.BadParameter as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from None
    max_steps, explore_steps = turn_limits(max_steps, explore_steps, budget)
    from orah import paths
    from orah.agent.engine import RunEngine, drop_env_for
    from orah.config import ConfigError, load_config
    from orah.dashboard.app import create_dashboard, serve_dashboard
    from orah.library import Library
    from orah.models import make_model
    from orah.sdk import Cameras, Robot
    from orah.session import CodeSession
    from orah.tools import ToolContext, build_tools

    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}")
        raise typer.Exit(1) from None
    agent = agent or cfg.default_agent
    for name in filter(None, (agent, critic_agent)):
        if name not in cfg.agents:
            typer.echo(f"unknown agent {name!r}; configured: {', '.join(cfg.agents)}")
            raise typer.Exit(2)
    daemon_host = cfg.daemon.host if cfg.daemon.host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    url = f"http://{daemon_host}:{cfg.daemon.port}"
    default = agent

    class _DashboardRun(RunEngine):
        """One run's engine plus the resources it owns; `close()` releases them."""

        def close(self) -> None:
            self.session.shutdown()
            self.robot.close()
            self.cams.close()

    def engine_factory(gate, on_event, judge, agent=None):
        # fresh model clients, SDK clients and code session for every run (a shut-down
        # CodeSession cannot be reused); whatever was built is closed if a later step fails
        # `agent`: the one picked on the page for this run, else the dashboard's default
        agent = agent or default
        made: list = []
        try:
            model = make_model(cfg.agents[agent], name=agent)
            critic = make_model(cfg.agents[critic_agent], name=critic_agent) if critic_agent else None
            robot = Robot(url, client="agent")
            made.append(robot)
            cams = Cameras(url, client="agent")
            made.append(cams)
            session = CodeSession(url, None, drop_env=drop_env_for(cfg))
            made.append(session)
            session.start()
            library = Library(paths.library_dir())

            def tools_factory(run_id: str):
                return build_tools(ToolContext(robot, cams, session, library, cfg, run_id))

            return _DashboardRun(cfg, model, critic, tools_factory, session, robot, cams,
                                 library, gate, judge, on_event, max_steps,
                                 explore_steps=explore_steps, agent_name=agent,
                           max_tokens=budget)
        except BaseException:
            for obj in reversed(made):
                try:
                    (obj.shutdown if isinstance(obj, CodeSession) else obj.close)()
                except Exception:  # noqa: BLE001, S110 - best effort; the original error wins
                    pass
            raise

    from orah.launcher import ensure_orahd, stop_orahd

    try:
        daemon = ensure_orahd(url, config, say=typer.echo)
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None
    try:
        web = create_dashboard(cfg, engine_factory, host=host, port=port, agent=agent,
                               max_tokens=budget)
        typer.echo(f"orah dashboard on http://{host}:{port} (orahd at {url}, agent {agent})")
        _open_browser(f"http://{host}:{port}")
        serve_dashboard(web, host, port)
    finally:
        stop_orahd(daemon)


def _open_browser(link: str) -> None:
    import threading
    import webbrowser

    threading.Timer(1.0, lambda: webbrowser.open(link)).start()


@app.command()
def run(
    agent: str | None = typer.Option(None, "--agent", help="Agent from the config (default: default_agent)."),
    critic_agent: str | None = typer.Option(None, "--critic-agent", help="Agent used as critic (default: the actor)."),
    max_steps: int | None = MaxStepsOpt,
    explore_steps: int | None = ExploreStepsOpt,
    host: str = typer.Option("127.0.0.1", "--host", help="Dashboard bind address."),
    port: int = typer.Option(8766, "--port", help="Dashboard port."),
    library: str = typer.Option("ask", "--library",
                                help="reuse the saved skills and notes, start fresh (the old "
                                     "library is archived, not deleted), or ask."),
    library_name_: str | None = typer.Option(
        None, "--library-name", help="Name the library this run uses (shown by `orah library "
                                     "list`, kept on its archive, used by `orah library load`)."),
    max_tokens: str | None = MaxTokensOpt,
    config: Path | None = ConfigOpt,
) -> None:
    """Start ORAH: the daemon (arm and cameras), the dashboard, and open it in the browser.
    Ctrl+C stops everything and leaves the arm holding its pose."""
    from orah import paths
    from orah.library import check_library_name, choose_library, set_library_name

    if library not in ("ask", "reuse", "fresh"):
        typer.echo("--library must be reuse, fresh or ask")
        raise typer.Exit(2)
    if library_name_ is not None:
        try:
            check_library_name(library_name_)
        except ValueError as exc:
            typer.echo(str(exc))
            raise typer.Exit(2) from None
    choose_library(library, ask=lambda q: typer.prompt(q, default="y"), say=typer.echo)
    if library_name_ is not None:
        set_library_name(paths.library_dir(), library_name_)
        typer.echo(f"library name: {library_name_}")
    dashboard(agent=agent, critic_agent=critic_agent, max_steps=max_steps,
              explore_steps=explore_steps, host=host, port=port, max_tokens=max_tokens,
              config=config)
