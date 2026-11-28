"""Judges: the operator (human), a critic model with a fresh context, or both."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from orah.agent.loop import encode_frame
from orah.agent.prompts import CRITIC_PROMPT
from orah.models import ImagePart, Message

__all__ = ["combine", "critic_verdict", "human_verdict", "parse_critic"]

_YES = {"y", "yes", "solved", "1", "true"}
_NO = {"n", "no", "0", "false"}
_UNSURE = {"?", "u", "unsure"}


def human_verdict(task: str, input_fn: Callable[[str], str] = input,
                  print_fn: Callable[[str], None] = print) -> dict:
    """Ask the operator at the terminal. Returns {"solved": bool | None, "note", "judge"}."""
    print_fn(f"Judge the attempt. Task: {task}")
    while True:
        ans = input_fn("Solved? [y]es / [n]o / [?] unsure: ").strip().lower()
        if ans in _YES | _NO | _UNSURE:
            break
        print_fn("please answer y, n or ?")
    solved = True if ans in _YES else False if ans in _NO else None
    note = input_fn("Note (optional, Enter to skip): ").strip()
    return {"solved": solved, "note": note, "judge": "human"}


def _candidates(text: str) -> list[str]:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    whole = [text[start:end + 1]] if 0 <= start < end else []
    return [*fenced, *whole]


def parse_critic(text: str) -> dict:
    for cand in _candidates(text or ""):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("solved"), bool):
            return {"solved": obj["solved"], "reasons": str(obj.get("reasons", "")),
                    "judge": "critic"}
    return {"solved": None, "reasons": f"critic reply unparseable: {(text or '')[:300]!r}",
            "judge": "critic"}


def critic_verdict(model: Any, task: str, cams: Any, robot: Any) -> dict:
    """Fresh context: the critic sees only the task, one new frame per camera and the robot
    state, never the actor's transcript, and is offered no tools."""
    notes, images = [], []
    try:
        names = cams.names()
    except Exception as exc:  # noqa: BLE001
        names, notes = [], [f"cameras unavailable: {exc}"]
    for name in names:
        try:
            images.append(ImagePart(name, encode_frame(cams.grab(name))))
        except Exception as exc:  # noqa: BLE001 - one bad camera must not hide the others
            notes.append(f"camera {name!r} failed: {exc}")
    try:
        s = robot.state()
        state = (f"joints (degrees, gripper 0 closed to 100 open): {json.dumps(s.get('joints'))}\n"
                 f"gripper tip xyz (metres, base frame): {json.dumps(s.get('ee_pose', {}).get('xyz'))}")
    except Exception as exc:  # noqa: BLE001
        state = f"robot state unavailable: {exc}"
    text = "\n\n".join([f"Task: {task}", "Robot state:\n" + state,
                        f"Images: {', '.join(i.label for i in images) or 'none'}", *notes])
    messages = [Message(role="system", text=CRITIC_PROMPT),
                Message(role="user", text=text, images=images)]
    try:
        reply = model.complete(messages, [])
    except Exception as exc:  # noqa: BLE001 - a failed critic is an unknown verdict
        return {"solved": None, "reasons": f"critic failed: {type(exc).__name__}: {exc}",
                "judge": "critic"}
    return parse_critic(reply.text)


def combine(human: dict, critic: dict) -> dict:
    """The human verdict is the ground truth; the critic's agreement is recorded."""
    h, c = human.get("solved"), critic.get("solved")
    return {
        "solved": h,
        "note": human.get("note", ""),
        "judge": "both",
        "critic_agrees": None if h is None or c is None else h == c,
        "human": human,
        "critic": critic,
    }
