"""Run engine: explore, operator-accepted inference attempts, judging, all timed.

Flow of `RunEngine.run(task)` (design addendum):
  explore (agent experiments, saves skills) -> `request_inference(plan)` -> awaiting_acceptance
  (operator resets the scene; accept, reject with a note, or end) -> inference (fresh context,
  restarted kernel, no `request_inference`) until `finish` -> judging -> solved ends the run,
  otherwise back to explore with the verdict. A stopped arm pauses the run until the operator
  resumes (`Gate.wait_operator`). Explore and inference time are monotonic clock segments;
  gate waits and judging are excluded. Hosts (`orah task`, the dashboard) observe the run through
  `Event`s and answer the operator questions through a `Gate`.
"""

from __future__ import annotations

import ast
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from orah import paths
from orah.agent import judge as judges
from orah.agent.loop import MODEL_ERROR, AgentLoop, LoopOutcome
from orah.agent.prompts import explore_prompt, inference_prompt
from orah.config import OrahConfig
from orah.tools import Tool, ToolResult

__all__ = [
    "PHASES",
    "REQUEST_INFERENCE",
    "STEP_LIMIT_REASON",
    "Attempt",
    "Event",
    "Gate",
    "RunEngine",
    "RunRefused",
    "RunResult",
    "TerminalGate",
    "drop_env_for",
]

RUN_MODES = ("explore", "inference")
# inference is execution only: the library is read, never written
WRITE_TOOLS = frozenset({"save_skill", "save_note"})
NO_PLAN = ("No plan was saved with this library. Read the notes and use the saved skills to "
           "solve the task.")
PHASES = ("explore", "awaiting_acceptance", "inference", "judging", "paused", "done")
JUDGE_MODES = ("human", "critic", "both")
ENDED_BY_OPERATOR = "ended by the operator"
STEP_LIMIT_REASON = "explore step limit reached"
NOTES_DIGEST_TURNS = 12  # explore turns between the agent's notes being given back to it
NOTES_DIGEST_CHARS = 12_000  # of all notes together; each keeps its newest part
NOTE_REMINDER_TURNS = 8  # explore turns without save_note before the budget line reminds

REQUEST_INFERENCE = Tool(
    "request_inference",
    "Call when you believe you can solve the task: first save everything the attempt needs as "
    "skills (and notes), then give your plan. The operator resets the scene and accepts or "
    "rejects. An accepted attempt runs in a fresh context with a restarted code kernel that "
    "sees only the task, this plan and the library.",
    {"type": "object",
     "properties": {"plan": {"type": "string",
                             "description": "How to solve the task with the saved skills."}},
     "required": ["plan"]},
    lambda args: ToolResult("error: request_inference is handled by the run engine"),
)


@dataclass
class Event:
    t: float  # wall clock, seconds since the epoch
    phase: str
    kind: str
    data: dict


@dataclass
class Attempt:
    inference_s: float
    verdict: dict
    tokens: int = 0  # input + output of this attempt's model calls (the judge's not counted)


@dataclass
class RunResult:
    run_id: str
    solved: bool | None
    attempts: list[Attempt]
    explore_s: float
    first_request_s: float | None
    folder: Path


class RunRefused(Exception):
    """The run cannot start (e.g. the arm is stop-latched)."""


class Gate(Protocol):
    def wait_acceptance(self, plan: str) -> tuple[str, str | None]:
        """("accept", None) | ("reject", note) | ("end", None)."""

    def judge(self, task: str, attempt: int) -> dict:
        """Human verdict for attempt number `attempt` (1-based): {"solved", "note", ...}."""

    def wait_operator(self, reason: str) -> str:
        """The run is paused (arm stopped, or `reason == STEP_LIMIT_REASON` when explore used
        its steps): return "continue" (resumed / more steps) or "end"."""


class TerminalGate:
    """Gate for `orah task`: asks at the terminal."""

    def __init__(self, input_fn: Callable[[str], str] = input,
                 print_fn: Callable[[str], None] = print):
        self.input = input_fn
        self.print = print_fn

    def _ask(self, prompt: str) -> str | None:
        try:
            return self.input(prompt)
        except EOFError:
            return None

    def wait_acceptance(self, plan: str) -> tuple[str, str | None]:
        self.print(f"\nThe agent requests an inference attempt. Plan:\n{plan}\n")
        while True:
            ans = self._ask("Reset the scene, then [a]ccept, [r]eject with a note, or [e]nd: ")
            if ans is None:
                return ("end", None)
            word, _, rest = ans.strip().partition(" ")
            word = word.lower()
            if word in ("a", "accept"):
                return ("accept", None)
            if word in ("e", "end"):
                return ("end", None)
            if word in ("r", "reject"):
                note = rest.strip() or (self._ask("Note for the agent: ") or "").strip()
                return ("reject", note or "rejected by the operator")
            self.print("please answer a, r or e")

    def judge(self, task: str, attempt: int) -> dict:
        self.print(f"\nAttempt {attempt} finished.")
        try:
            return judges.human_verdict(task, self.input, self.print)
        except EOFError:
            return {"solved": None, "note": "no answer (input closed)", "judge": "human"}

    def wait_operator(self, reason: str) -> str:
        if reason == STEP_LIMIT_REASON:
            prompt = f"{reason}: press Enter to continue exploring or type 'end' "
        elif reason.startswith(MODEL_ERROR):
            prompt = (f"the model call failed ({reason}). Check the model server, then press "
                      "Enter to retry or type 'end' ")
        else:
            prompt = (f"arm stopped: {reason}. Run `orah resume` in another terminal, then "
                      "press Enter to continue or type 'end' ")
        ans = self._ask(prompt)
        return "end" if ans is None or ans.strip().lower() == "end" else "continue"


def _warn(msg: str) -> None:
    print(f"orah: {msg}", file=sys.stderr, flush=True)


def drop_env_for(cfg: OrahConfig) -> set[str]:
    """Env vars holding the configured agents' API keys, removed from the code kernel."""
    return {a.key_env for a in cfg.agents.values() if a.key_env}


class _DaemonEvents:
    """POSTs engine events to orahd `/events` as kind `engine.<kind>`; the daemon stores them
    as `client.engine.<kind>` in the run's events.jsonl. Best effort, short timeout."""

    def __init__(self, url: str, run_id: Callable[[], str | None]):
        self.http = httpx.Client(base_url=url, timeout=2.0)
        self.run_id = run_id
        self.failures = 0

    def __call__(self, kind: str, payload: dict) -> None:
        if self.failures >= 3:  # daemon gone: stop paying the timeout on every event
            return
        headers = {"X-Orah-Client": "agent"}
        if rid := self.run_id():
            headers["X-Orah-Run"] = rid
        try:
            self.http.post("/events", json={"kind": kind, "payload": payload},
                           headers=headers).raise_for_status()
            self.failures = 0
        except httpx.HTTPError:
            self.failures += 1

    def close(self) -> None:
        self.http.close()


def _imported_skills(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    names: set[str] = set()
    aliases = {"orah_lib"}  # names bound to the package itself (`import orah_lib as L`)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases |= {a.asname or a.name for a in node.names if a.name == "orah_lib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "orah_lib":
                names |= {a.name for a in node.names if a.name != "*"}
            elif node.module.startswith("orah_lib."):
                names.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            names |= {a.name.split(".")[1] for a in node.names if a.name.startswith("orah_lib.")}
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
              and node.value.id in aliases):
            names.add(node.attr)
    return names


class _Ended(Exception):
    """Internal: the run ends now (operator end, cancel, limits)."""

    def __init__(self, solved: bool | None, note: str):
        super().__init__(note)
        self.solved, self.note = solved, note


@dataclass
class _Timers:
    clock: Callable[[], float]
    explore_s: float = 0.0
    inference: list[float] = field(default_factory=list)
    running: str | None = None
    since: float = 0.0

    def switch(self, phase: str) -> None:
        now = self.clock()
        if self.running == "explore":
            self.explore_s += now - self.since
        elif self.running == "inference":
            self.inference[-1] += now - self.since
        self.running = phase if phase in ("explore", "inference") else None
        self.since = now

    def current_explore(self) -> float:
        extra = self.clock() - self.since if self.running == "explore" else 0.0
        return self.explore_s + extra


class RunEngine:
    def __init__(
        self,
        cfg: OrahConfig,
        model: Any,
        critic_model: Any,
        tools_factory: Callable[[str], list[Tool]],
        session: Any,
        robot: Any,
        cams: Any,
        library: Any,
        gate: Gate,
        judge_mode: str,
        on_event: Callable[[Event], None] | None,
        max_steps: int = 40,
        *,
        explore_steps: int = 80,
        agent_name: str | None = None,
        max_tokens: int | None = None,
        runs_dir: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        post_event: Callable[[str, dict], None] | None = None,
    ):
        if judge_mode not in JUDGE_MODES:
            raise ValueError(f"judge must be one of {', '.join(JUDGE_MODES)}, got {judge_mode!r}")
        self.cfg = cfg
        self.model = model
        self.critic_model = critic_model
        self.tools_factory = tools_factory
        self.session = session
        self.robot = robot
        self.cams = cams
        self.library = library
        self.gate = gate
        self.judge_mode = judge_mode
        self.on_event = on_event
        self.max_steps = max_steps  # per inference attempt
        self.explore_steps = explore_steps  # per explore segment, extendable by the operator
        self.agent_name = agent_name or cfg.default_agent
        agent = cfg.agents.get(self.agent_name)
        self.max_images = agent.max_images_in_context if agent else 6
        self.runs_dir = Path(runs_dir) if runs_dir is not None else paths.runs_dir()
        self.clock = clock
        self._post = post_event
        self._own_post: _DaemonEvents | None = None
        self._cancel = threading.Event()
        self.max_tokens = max_tokens  # whole run (explore + inference); None = no limit
        self._budget_hit = False
        self._turns_since_note = 0  # explore turns since the agent last wrote a note
        self._run_notes: list[str] = []  # names of the notes written in this run, in order
        self._turns_since_digest = 0
        self._inbox: list[tuple[str, str]] = []  # (phase written in, text)
        self._inbox_lock = threading.Lock()
        self.run_id: str | None = None
        self.phase = "idle"

    # ---- public --------------------------------------------------------------------------

    def say(self, text: str) -> None:
        """An operator message for the agent, from another thread. It is read at the next
        model turn of the same kind of phase it was written in: a hint written while the agent
        explores (or waits for you) never leaks into a clean inference attempt. Messages read
        during inference are counted, since that attempt had help."""
        with self._inbox_lock:
            self._inbox.append(("inference" if self.phase == "inference" else "explore", text))

    def _take_inbox(self) -> list[str]:
        phase = "inference" if self.phase == "inference" else "explore"
        with self._inbox_lock:
            notes = [t for p, t in self._inbox if p == phase]
            self._inbox = [(p, t) for p, t in self._inbox if p != phase]
        if notes:
            self.operator_messages[phase] += len(notes)
        return notes

    def cancel(self, halt: Callable[[], Any] | None = None) -> None:
        """Operator end from another thread: halt now, then end at the next step boundary.

        While a run is open the arm is stopped at once (`halt`, e.g. the operator client's
        stop; default this engine's robot.stop) and the running cell is interrupted, so
        nothing keeps moving while the engine winds down and ends the run. Before a run has
        started nothing can be moving, so only the flag is set.
        """
        self._cancel.set()
        if self.run_id is None or getattr(self, "_ended", True):
            return
        steps = [("stop the arm", halt or self.robot.stop),
                 ("interrupt the code", getattr(self.session, "interrupt", None))]
        for name, step in steps:
            if step is None:
                continue
            try:
                step()
            except Exception as err:  # noqa: BLE001 - best effort; the run still ends
                _warn(f"cancel: could not {name}: {type(err).__name__} {err}")

    def run(self, task: str, mode: str = "explore") -> RunResult:
        """`mode` "explore" explores and requests attempts (the usual run); "inference" skips
        exploring: one attempt from the saved library and its last plan, then the verdict."""
        if mode not in RUN_MODES:
            raise ValueError(f"mode must be one of {RUN_MODES}, got {mode!r}")
        self.mode = mode
        try:
            return self._run_once(task)
        finally:
            self._cancel.clear()  # a cancel issued before or during start is honoured first

    def _run_once(self, task: str) -> RunResult:
        self.phase = "idle"
        st = self.robot.state()
        if st.get("stop_latched"):  # R35: /runs would auto-resume; only the operator may
            raise RunRefused(f"the arm is stopped (by {st.get('latched_by') or 'unknown'}); "
                             "run `orah resume`, then start the run")
        self.task = task
        self.timers = _Timers(self.clock)
        self.attempts: list[Attempt] = []
        self.first_request_s: float | None = None
        # tokens per phase: explore (incl. its segments) and inference (all attempts)
        self.tokens = {"explore": {"input": 0, "output": 0},
                       "inference": {"input": 0, "output": 0}}
        self.operator_messages = {"explore": 0, "inference": 0}
        self._cells: list[str] | None = None  # run_python code of the current inference attempt
        self._ended = False
        self.run_id = self.robot.start_run(task, agent=self.agent_name)
        self.cams.run_id = self.run_id
        self.folder = self.runs_dir / self.run_id
        if self._post is None and hasattr(self.robot, "url"):
            self._own_post = _DaemonEvents(self.robot.url, lambda: self.run_id)
            self._post = self._own_post
        try:
            self.session.set_run_id(self.run_id)
            try:
                solved, note = self._run()
            except _Ended as end:
                solved, note = end.solved, end.note
            return self._finish(solved, note)
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            if self._own_post is not None:
                self._own_post.close()
                self._post = self._own_post = None

    # ---- flow ----------------------------------------------------------------------------

    def _run(self) -> tuple[bool | None, str]:
        tools = [self._wrap(t) for t in self.tools_factory(self.run_id)]
        self.tools = tools
        if getattr(self, "mode", "explore") == "inference":
            attempt = self._attempt(self.library.last_plan() or NO_PLAN)
            v = attempt.verdict
            if v.get("solved") is True:
                return True, "solved in an inference only attempt"
            return v.get("solved"), ("inference only attempt judged not solved: "
                                     f"{v.get('note') or v.get('reasons') or 'no reasons given'}")
        explore_tools = [*tools, REQUEST_INFERENCE]
        hits = self.library.search(self.task, k=5)
        loop = self._loop(explore_tools, "transcript.jsonl",
                          explore_prompt(self.cfg, explore_tools, hits))
        loop.add_user_message(f"Task: {self.task}")
        self._set_phase("explore")
        while True:
            out = self._step(loop, {"request_inference", "finish"}, "explore",
                             self.explore_steps)
            if out.tool_name == "finish":
                summary = (out.args or {}).get("summary", "")
                raise _Ended(False, f"the agent finished during explore without a solved "
                                    f"attempt: {summary}")
            plan = (out.args or {}).get("plan")
            if not isinstance(plan, str) or not plan.strip():
                loop.answer(out, "error: plan must be a non-empty string")
                continue
            self.library.save_plan(plan)  # an inference only run starts from the latest plan
            if self.first_request_s is None:
                self.first_request_s = self.timers.current_explore()
            self._emit("inference_requested", {"plan": plan})
            self._set_phase("awaiting_acceptance")
            answer = self.gate.wait_acceptance(plan)
            decision, note = (answer if isinstance(answer, tuple) and len(answer) == 2
                              else (None, None))
            if decision not in ("accept", "reject"):
                if decision != "end":  # only an explicit "accept" may start an attempt
                    self._emit("error", {"message": f"the gate returned {answer!r}, not "
                                                    "accept/reject/end; ending the run"})
                raise _Ended(False, ENDED_BY_OPERATOR)
            if decision == "reject":
                loop.answer(out, f"The operator rejected the inference request: {note}. "
                                 "Keep exploring and request inference again when ready.")
                self._set_phase("explore")
                continue
            attempt = self._attempt(plan)
            if attempt.verdict.get("solved") is True:
                return True, f"solved in attempt {len(self.attempts)}"
            v = attempt.verdict
            reasons = v.get("note") or v.get("reasons") or "no reasons given"
            critic = v.get("critic", {}).get("reasons") if isinstance(v.get("critic"), dict) else None
            n = len(self.attempts)
            loop.answer(out, f"Inference attempt {n} was judged not solved "
                             f"(solved: {v.get('solved')}). Reasons: {reasons}"
                             + (f" Critic: {critic}" if critic else "")
                             + f"\nHow the attempt ended: {v.get('attempt_end', 'unknown')}. "
                             f"Its full transcript is transcript-attempt-{n}.jsonl in the run "
                             "folder.")
            loop.add_user_message(
                "The code kernel was restarted for the inference attempt: variables are gone; "
                "re-import skills. Keep exploring, fix what failed, save it, and request "
                "inference again.")
            self._set_phase("explore")

    def _attempt(self, plan: str) -> Attempt:
        n = len(self.attempts) + 1
        self.session.restart()  # only saved skills carry over
        tools = [t for t in self.tools if t.name not in WRITE_TOOLS]  # no request_inference
        self.attempt_tokens = {"input": 0, "output": 0}
        self._emit("tokens", {**{p: dict(v) for p, v in self.tokens.items()},
                              "attempt": dict(self.attempt_tokens)})  # the counter starts at 0
        hits = self.library.search(self.task, k=5)
        loop = self._loop(tools, f"transcript-attempt-{n}.jsonl",
                          inference_prompt(self.cfg, tools, plan, hits))
        loop.add_user_message(f"Task: {self.task}")
        self.timers.inference.append(0.0)
        self._cells = []
        self._set_phase("inference")
        try:
            out = self._step(loop, {"finish"}, "inference", self.max_steps)
        except BaseException as exc:
            self._cells = None
            self.timers.switch("ended")  # stop the clock; keep the partial inference time
            end = (exc.note if isinstance(exc, _Ended) and self._budget_hit
                   else "ended by operator" if isinstance(exc, _Ended)
                   else f"interrupted ({type(exc).__name__})")
            attempt = Attempt(round(self.timers.inference[-1], 3),
                              {"solved": None, "attempt_end": end}, self._attempt_used())
            self.attempts.append(attempt)
            self._emit("verdict", {"attempt": n, "verdict": attempt.verdict,
                                   "inference_s": attempt.inference_s,
                                   "tokens": attempt.tokens})
            raise
        cells, self._cells = self._cells, None
        self._set_phase("judging")
        verdict = self._judge(n)
        if out.kind == "max_steps":
            verdict["attempt_end"] = f"step limit ({self.max_steps}) reached before finish"
        else:
            verdict["attempt_end"] = f"finish: {(out.args or {}).get('summary', '')}"
        attempt = Attempt(round(self.timers.inference[-1], 3), verdict, self._attempt_used())
        self.attempts.append(attempt)
        self._emit("verdict", {"attempt": n, "verdict": verdict,
                               "inference_s": attempt.inference_s, "tokens": attempt.tokens})
        self._record_uses(cells, verdict.get("solved"))
        return attempt

    def _step(self, loop: AgentLoop, stop_tools: set[str], phase: str,
              steps: int) -> LoopOutcome:
        """step_until, pausing for the operator whenever the arm was stopped and, in explore,
        when the step limit is reached (R37: the operator grants more steps or ends)."""
        loop.max_steps = steps
        while True:
            out = loop.step_until(stop_tools)
            if self._budget_hit and not self._cancel.is_set():
                raise _Ended(False, self._budget_note())  # out of budget counts as not solved
            if out.kind == "interrupted" or self._cancel.is_set():  # cancel stopped the arm
                raise _Ended(False, ENDED_BY_OPERATOR)
            if out.kind == "max_steps" and phase == "explore":
                self._wait_operator(STEP_LIMIT_REASON)
                loop.add_user_message(f"You used {steps} steps; the operator granted {steps} "
                                      "more steps. Request inference when you are ready.")
                self._set_phase(phase)
                continue
            if out.kind != "halted":
                return out
            reason = (out.args or {}).get("reason", "stopped")
            model_failed = reason.startswith(MODEL_ERROR)
            self._emit("error", {"message": reason if model_failed else f"arm stopped: {reason}",
                                 "paused": True})
            self._wait_operator(reason)
            if model_failed:
                loop.add_user_message(f"Your last turn failed ({reason}); the operator resumed "
                                      "the run. Carry on with the task.")
            else:
                loop.add_user_message(f"The operator resumed the arm after the stop ({reason}). "
                                      "You can move again.")
            self._set_phase(phase)

    def _wait_operator(self, reason: str) -> None:
        while True:
            self._set_phase("paused", {"reason": reason})  # one paused event per wait
            answer = self.gate.wait_operator(reason)
            if answer != "continue":
                if answer != "end":
                    self._emit("error", {"message": f"the gate returned {answer!r}, not "
                                                    "continue/end; ending the run"})
                raise _Ended(False, ENDED_BY_OPERATOR)
            try:
                st = self.robot.state()
            except Exception:  # noqa: BLE001 - cannot check; trust the operator
                return
            if not st.get("stop_latched"):
                return
            reason = (f"the arm is still stopped (by {st.get('latched_by') or 'unknown'}); "
                      "run `orah resume` first")

    def _judge(self, n: int) -> dict:
        critic_model = self.critic_model or self.model
        if self.judge_mode == "critic":
            return judges.critic_verdict(critic_model, self.task, self.cams, self.robot)
        if self.judge_mode == "human":
            return dict(self.gate.judge(self.task, n))
        critic = judges.critic_verdict(critic_model, self.task, self.cams, self.robot)
        return judges.combine(dict(self.gate.judge(self.task, n)), critic)

    def _record_uses(self, cells: list[str] | None, solved: bool | None) -> None:
        names: set[str] = set()
        for code in cells or []:
            names |= _imported_skills(code)
        for name in sorted(names):
            try:
                self.library.record_use(name, self.run_id, solved)
            except (KeyError, ValueError, OSError):
                pass  # not a saved skill (or the index is unreadable): nothing to credit

    # ---- end -----------------------------------------------------------------------------

    def _timing(self) -> dict:
        return {
            "explore_s": round(self.timers.current_explore(), 3),
            "first_request_s": (None if self.first_request_s is None
                                else round(self.first_request_s, 3)),
            "attempts": [{"inference_s": a.inference_s, "tokens": a.tokens,
                          "solved": a.verdict.get("solved")} for a in self.attempts],
            "tokens": {p: dict(v) for p, v in self.tokens.items()},
            # operator hints the agent read; any during inference means the attempt had help
            "operator_messages": dict(getattr(self, "operator_messages", {})),
            "max_tokens": self.max_tokens,
        }

    def _attempt_used(self) -> int:
        t = getattr(self, "attempt_tokens", None) or {}
        return int(t.get("input", 0)) + int(t.get("output", 0))

    def _tokens_used(self) -> int:
        return sum(v["input"] + v["output"] for v in self.tokens.values())

    def _budget_status(self) -> str:
        """Appended to the last tool result of every turn (see AgentLoop.status)."""
        used = self._tokens_used()
        if self.max_tokens:
            line = f"tokens used this run: {used:,} of {self.max_tokens:,} ({100 * used / self.max_tokens:.0f}%)"
        else:
            line = f"tokens used this run: {used:,}"
        if self.phase != "inference":
            self._turns_since_note += 1
            if self._turns_since_note >= NOTE_REMINDER_TURNS:
                line += (f"; no note written in {self._turns_since_note} turns: add what you "
                         "found to a note with save_note (append true)")
        return line

    def _notes_digest(self) -> str | None:
        """Every NOTES_DIGEST_TURNS explore turns, the notes written this run as one message:
        the context drops old results, so this is how the agent rereads its own memory."""
        if self.phase == "inference":
            return None
        self._turns_since_digest += 1
        if self._turns_since_digest <= NOTES_DIGEST_TURNS or not self._run_notes:
            return None
        self._turns_since_digest = 0
        share = NOTES_DIGEST_CHARS // len(self._run_notes)
        parts = []
        for name in self._run_notes:
            try:
                body = self.library.read(name).body.strip()
            except KeyError:
                continue
            if len(body) > share:
                body = "[... older part in read_entry]\n" + body[-share:]
            parts.append(f"### {name}\n{body}")
        if not parts:
            return None
        return ("[your notes so far, given back every few turns; correct any that turned out "
                "wrong with save_note]\n\n" + "\n\n".join(parts))

    def _budget_note(self) -> str:
        return f"token limit reached ({self._tokens_used():,} of {self.max_tokens:,})"

    def _final_verdict(self, solved: bool | None, note: str) -> dict:
        return {"solved": solved, "note": note, "judge": self.judge_mode,
                "attempts": [a.verdict for a in self.attempts], "timing": self._timing()}

    def _finish(self, solved: bool | None, note: str) -> RunResult:
        self.timers.switch("done")
        verdict = self._final_verdict(solved, note)
        try:
            if self.robot.end_run(verdict) is False:  # e.g. orahd shut down and ended it
                self._emit("error", {"message": "the run had already ended in orahd; its "
                                                "first verdict is kept there"})
        except Exception as exc:  # noqa: BLE001 - the result still counts locally
            self._emit("error", {"message": f"could not end the run in orahd: {exc}"})
        self._ended = True
        self.cams.run_id = None
        self._set_phase("done", {"solved": solved, "note": note, "timing": verdict["timing"]})
        return RunResult(self.run_id, solved, list(self.attempts), verdict["timing"]["explore_s"],
                         verdict["timing"]["first_request_s"], self.folder)

    def _abort(self, exc: BaseException) -> None:
        """Bounded cleanup (each step has its own 10 s timeout, all best effort): stop the arm,
        then kill the kernel so no cell keeps commanding it, then end the run noting the
        interruption. A second Ctrl-C during a step skips only that step."""
        what = type(exc).__name__ + (f": {exc}" if str(exc) else "")
        if self.timers.running:
            self.timers.switch("done")
        steps = [("stop the arm", self.robot.stop),
                 ("shut the kernel down", self.session.shutdown)]
        if not self._ended:
            steps.append(("end the run", lambda: self.robot.end_run(
                self._final_verdict(None, f"interrupted ({what})"))))
        for name, step in steps:
            try:
                step()
            except BaseException as err:  # noqa: BLE001 - daemon/kernel gone, or a 2nd Ctrl-C
                _warn(f"cleanup: could not {name}: {type(err).__name__} {err}")
        self._ended = True
        self.cams.run_id = None
        self._emit("error", {"message": f"run interrupted: {what}"})
        self.phase = "done"
        self._emit("phase", {"phase": "done", "solved": None, "note": f"interrupted ({what})"})

    # ---- plumbing ------------------------------------------------------------------------

    def _loop(self, tools: list[Tool], transcript: str, system: str) -> AgentLoop:
        return AgentLoop(self.model, tools, self.folder / transcript, self.max_steps,
                         self.max_images, self._loop_event, system=system,
                         should_stop=lambda: self._cancel.is_set() or self._budget_hit,
                         halt_check=self._halt_check,
                         inbox=self._take_inbox, status=self._budget_status,
                         reminder=self._notes_digest)

    def _wrap(self, tool: Tool) -> Tool:
        if tool.name == "save_note":
            note = tool.handler

            def noted(args: dict) -> ToolResult:
                res = note(args)
                if not res.text.startswith("error"):
                    self._turns_since_note = 0
                    name = args.get("name") if isinstance(args, dict) else None
                    if isinstance(name, str) and name not in self._run_notes:
                        self._run_notes.append(name)
                return res

            return Tool(tool.name, tool.description, tool.schema, noted)
        if tool.name != "run_python":
            return tool
        inner = tool.handler

        def handler(args: dict) -> ToolResult:
            res = inner(args)
            # R38: every cell the kernel executed counts, also one that raised or timed out
            # (a failed use); only calls the registry refused before running ("error: ...",
            # with a space; cell errors are "error:\n") are not uses
            ran = not res.text.startswith("error: ")
            if ran and self._cells is not None and isinstance(args, dict) and isinstance(
                    args.get("code"), str):
                self._cells.append(args["code"])
            return res

        return Tool(tool.name, tool.description, tool.schema, handler)

    def _halt_check(self, name: str, res: ToolResult) -> str | None:
        """A cell may have been stopped mid move; a code-session timeout stop is not one
        (the session resumes it before the next cell)."""
        if name != "run_python":
            return None
        try:
            st = self.robot.state()
        except Exception:  # noqa: BLE001
            return None
        by = st.get("latched_by")
        if st.get("stop_latched") and by != "code-session":
            return f"the arm was stopped during run_python (by {by or 'unknown'})"
        return None

    def _set_phase(self, phase: str, extra: dict | None = None) -> None:
        self.timers.switch(phase)
        self.phase = phase
        self._emit("phase", {"phase": phase, **(extra or {})})
        inf = self.timers.inference[-1] if self.timers.inference else 0.0
        self._emit("timer", {"explore_s": round(self.timers.explore_s, 3),
                             "inference_s": round(inf, 3),
                             "running": self.timers.running})

    def _loop_event(self, kind: str, data: dict) -> None:
        if kind == "usage":
            inference = self.phase == "inference"
            bucket = self.tokens["inference" if inference else "explore"]
            for k in ("input", "output"):
                n = int(data.get(k, 0) or 0)
                bucket[k] += n
                if inference:
                    self.attempt_tokens[k] += n
            payload = {p: dict(v) for p, v in self.tokens.items()}
            if inference:
                payload["attempt"] = dict(self.attempt_tokens)
            self._emit("tokens", payload)
            if self.max_tokens and not self._budget_hit and self._tokens_used() >= self.max_tokens:
                self._budget_hit = True  # the loop stops before its next model turn
                self._emit("error", {"message": f"token limit reached: {self._tokens_used():,} of "
                                                f"{self.max_tokens:,}; the run ends"})
            return
        self._emit(kind, data)

    def _emit(self, kind: str, data: dict) -> None:
        ev = Event(time.time(), self.phase, kind, data)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception as err:  # noqa: BLE001 - a broken display must not end the run
                _warn(f"event display failed: {err}")
        if self._post and kind != "live_delta":  # live pieces are display only, not logged
            try:
                self._post(f"engine.{kind}", {"phase": self.phase, **data})
            except Exception as err:  # noqa: BLE001
                _warn(f"could not log event {kind!r}: {err}")
