"""`orahd` entry point: open the arm, serve the HTTP API, and stop, hold and disconnect on exit."""

import argparse
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import uvicorn

from orah.backends import make_arm
from orah.config import ConfigError, load_config
from orah.daemon.app import create_app


class _Server(uvicorn.Server):
    """uvicorn server that halts motion as soon as SIGINT/SIGTERM arrives.

    uvicorn's graceful shutdown waits for in-flight requests, which would let a running move
    finish; stopping first makes that request return `stopped` at once.
    """

    def __init__(self, config: uvicorn.Config, on_exit: Callable[[], None]):
        super().__init__(config)
        self._on_exit = on_exit

    def handle_exit(self, sig, frame) -> None:
        threading.Thread(target=self._on_exit, daemon=True).start()  # stop() may wait
        super().handle_exit(sig, frame)
        self._captured_signals.clear()


def serve(app, host: str, port: int) -> None:
    _Server(uvicorn.Config(app, host=host, port=port), app.state.ctl.stop).run()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="orahd", description="ORAH hardware daemon")
    p.add_argument("--config", type=Path, default=None, help="config file (default: ORAH_CONFIG "
                   "or the user config dir)")
    p.add_argument("--host", default=None, help="bind address (default: daemon.host)")
    p.add_argument("--port", type=int, default=None, help="bind port (default: daemon.port)")
    args = p.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"orahd: invalid config: {exc}", file=sys.stderr)
        sys.exit(2)
    host = args.host or cfg.daemon.host
    port = args.port if args.port is not None else cfg.daemon.port

    arm = make_arm(cfg.robot)
    try:
        arm.connect()
    except OSError as exc:  # ConnectionError is an OSError
        print(
            f"orahd: cannot open arm on {cfg.robot.port}: {exc}. "
            "Is another program (e.g. lerobot teleop) using it?",
            file=sys.stderr,
        )
        sys.exit(2)
    try:
        app = create_app(cfg, arm=arm, bind_host=host)
    except BaseException:
        arm.disconnect()
        raise
    try:
        serve(app, host, port)
    finally:
        app.state.shutdown()
        print("orahd: stopped; the arm holds with torque on; disconnected", file=sys.stderr)


if __name__ == "__main__":
    main()
