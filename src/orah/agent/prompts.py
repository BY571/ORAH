"""System prompts for the explore phase, the inference attempt and the critic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from orah.config import OrahConfig, WorkspaceSector
from orah.so101 import PAN_AXIS_X_M

__all__ = ["CRITIC_PROMPT", "explore_prompt", "format_hits", "inference_prompt"]

CRITIC_PROMPT = (
    "You are the judge of a robot task. You see the task, one fresh image from every camera "
    "and the robot state, nothing else. Judge only from these images and the state: did the "
    "robot solve the task as stated? If the images do not show it clearly, say not solved. "
    'Reply with JSON only, exactly {"solved": true or false, "reasons": "one or two sentences"}.'
)


def _workspace(cfg: OrahConfig) -> str:
    ws = cfg.robot.workspace
    if isinstance(ws, WorkspaceSector):
        if ws.z is None:
            return (
                "Workspace the gripper tip must stay in, around the base's turning axis (the "
                f"vertical line x = {PAN_AXIS_X_M} m, y = 0): straight distance from the point "
                f"({PAN_AXIS_X_M}, 0, 0) {list(ws.radius)} m, direction atan2(y, x - "
                f"{PAN_AXIS_X_M}) {list(ws.angle)} degrees (0 = straight ahead, positive = left),"
                " and above the table."
            )
        return (
            "Workspace the gripper tip must stay in, a slice of a ring around the base's turning "
            f"axis (the vertical line x = {PAN_AXIS_X_M} m, y = 0): horizontal distance from that "
            f"axis {list(ws.radius)} m, direction atan2(y, x - {PAN_AXIS_X_M}) {list(ws.angle)} "
            f"degrees (0 = straight ahead, positive = left), z {list(ws.z)} m."
        )
    return f"Workspace box the gripper tip must stay in: x {list(ws.x)}, y {list(ws.y)}, z {list(ws.z)} m."


def _robot_frame(cfg: OrahConfig) -> str:
    return (
        "## The robot\n"
        "An SO-101 six joint arm with a parallel gripper. Units: joints in degrees, gripper "
        "0 (closed) to 100 (open), positions in metres in the robot base frame (x forward, "
        "y left, z up, origin at the base), rotations as roll/pitch/yaw radians.\n"
        f"{_workspace(cfg)} The table is at z = {cfg.robot.table_z} m.\n"
        "The gripper tip is a fixed point near the fingertips, about 16 cm beyond the wrist "
        "joint. Its rotation R = Rz(yaw) Ry(pitch) Rx(roll) (extrinsic x, y, z); the fingers "
        "point along R's third column, so roll, pitch, yaw = (pi, 0, 0) points them straight "
        "down. Orientation is a soft goal: a move with roll, pitch and yaw tries to match it "
        "but may come close only, and a move without them keeps roughly the current "
        "orientation. A move that reports done can still land a centimetre or two from its "
        "target; every move result gives the tip position it really reached.\n"
        "Every move is safety checked by the daemon (joint limits, table, workspace, speed "
        "caps). A rejected move comes back as a tool result with the reason; the arm did not "
        "move, so adjust and retry. If a move comes back stopped or watchdog, the arm halted "
        "and holds: only the operator can clear that, so the run pauses until they do. Do not "
        "call the stop tool unless something is unsafe; after it you cannot move again until "
        "the operator resumes."
    )


CAMERA_MOUNTS = {
    "wrist": "on the gripper, moving with it; the jaws are at the bottom of the image",
    "overview": "fixed, looking at the robot and the table it works on",
}


def _cameras(cfg: OrahConfig) -> str:
    if not cfg.cameras:
        return "## Cameras\nNo cameras are configured."
    lines = ["## Cameras", ("observe returns one image per camera, labelled `<camera> @ step <n>`. "
             "Only the newest images stay in your context; older ones are replaced by a note "
             "with their file path.")]
    for name, cam in cfg.cameras.items():
        rot = f", image rotated {cam.rotation} degrees" if cam.rotation else ""
        mount = f", {CAMERA_MOUNTS[name]}" if name in CAMERA_MOUNTS else ""
        lines.append(f"- {name}: {cam.width}x{cam.height}{rot}{mount}")
    return "\n".join(lines)


def _compute(cfg: OrahConfig) -> str:
    if not cfg.compute:
        return "## Compute\nNo extra compute machines are configured."
    lines = ["## Compute (from list_compute; informational, dispatch is not supported yet)"]
    for name, c in cfg.compute.items():
        desc = f", {c.description}" if c.description else ""
        lines.append(f"- {name}: {c.kind}, use: {', '.join(c.use)}{desc}")
    return "\n".join(lines)


def format_hits(library_hits: Sequence[Any]) -> str:
    """Library entries (`Library.search` results) as a bulleted list."""
    if not library_hits:
        return "## Library\nNo saved skills or notes match this task yet."
    lines = ["## Library entries that may help (read_entry shows the full text)"]
    for e in library_hits:
        judged = [u for u in e.uses if u.get("solved") is not None]
        record = (f", solved {sum(bool(u['solved']) for u in judged)}/{len(judged)} judged uses"
                  if judged else "")
        desc = f": {e.description}" if e.description else ""
        how = f" (`from orah_lib import {e.name}`)" if e.kind == "skill" else ""
        lines.append(f"- {e.kind} {e.name}{how}{desc}{record}")
    return "\n".join(lines)


CODE_API = """## Code in run_python
The session is persistent and has these names preloaded (do not import them):
- `robot.move_to(x, y, z, roll=None, pitch=None, yaw=None, speed=1.0)`: give all three angles or none.
- `robot.move_delta(dx=0, dy=0, dz=0, speed=1.0)`: relative move of the tip, metres.
- `robot.move_joints(*, speed=1.0, **joints)`: keywords, e.g. `robot.move_joints(wrist_flex=30)`.
- `robot.gripper(opening)` (0 closed to 100 open), `robot.home()`.
- Every move returns a `MoveResult` with `.status` ("done", "rejected", "stopped", "watchdog", "error"), `.reason`, `.final_joints` and `.tip_xyz`. Check `.status` after every move: a rejected move did not move the arm.
- `robot.state()`: dict with `joints`, `ee_pose` (`xyz`, `rpy`), `moving`, `torque`, `stop_latched`, `stop_reason`.
- `cams.grab(name)`: one fresh RGB uint8 image (height x width x 3); `cams.grab_all()`: dict of all.
- `show(img)`: return an RGB image to you, e.g. a crop with a grid you drew.
- `np`, `cv2`.
- `from orah.kinematics import Kinematics, Pose`: `K = Kinematics()`, `K.fk(joints)` gives a Pose (`.xyz`, `.rpy`), `K.ik(Pose(xyz, rpy), seed_joints)` gives joints or raises. It runs offline without moving the arm, so check reachability here instead of trying moves; the daemon still checks joint limits, the table and the workspace, so a move can be rejected anyway.
Use only this API and the tools; do not read or list files outside the session."""


def _tools(tools: Sequence[Any]) -> str:
    return "## Tools\n" + ", ".join(t.name for t in tools)


METHOD = """## How to explore
Work from first principles and build your understanding step by step. Know before you act:
1. Scene. Look at every camera. Write down what each one shows, where the robot base is, which objects there are, and what is still unclear. Save it with save_note.
2. Motion. Move the tip a few centimetres along x, then y, then z, looking after each move. Learn how each robot direction appears in each camera image. Save it.
3. Gripper. Open and close it; learn what the wrist camera shows when the gripper is above something and how wide it opens.
4. Locate. Before a move, predict where the tip will appear in the image; then move and compare. Turn what you learn into code that maps what you see to robot coordinates, and check it on a new point.
5. Do. Build the task from small steps you have checked, save each working step as a skill, and request inference as soon as one plan seems plausible: a failed attempt tells you what to fix.
Run one experiment per hypothesis and say what result you expect before you run it. If two approaches fail, stop and write down what you know before trying a third. Think briefly, then test: the robot answers faster than you can derive it. Save notes and skills as you learn, not at the end: the library is all that survives into the inference attempt and into later runs. After each turn you see how many turns are left in this phase and the tokens used this run; plan for them."""


def explore_prompt(cfg: OrahConfig, tools: Sequence[Any], library_hits: Sequence[Any]) -> str:
    return "\n\n".join([
        ("You control a real robot arm through tools. This is the explore phase: work out how "
        "to solve the task the user gives you. Look at the cameras, find out how commands move "
        "the arm, write and test code with run_python, and save what works with save_skill and "
        "save_note."),
        METHOD,
        _robot_frame(cfg),
        _cameras(cfg),
        CODE_API,
        _compute(cfg),
        format_hits(library_hits),
        ("## Skills\nSaved skills import with `from orah_lib import name` in run_python. After "
        "save_skill, re-import the skill: names imported earlier still hold the old code."),
        _tools(tools),
        ("## How this run works\nExplore freely; when you believe you can solve the task, save "
        "what you need as skills and call `request_inference` with your plan. The operator then "
        "resets the scene and accepts or rejects (with a note). An accepted attempt starts "
        "from a fresh context and a restarted code kernel: it sees only the task, your plan and "
        "the library, so everything it needs must be saved. If the attempt fails you come back "
        "here with the verdict and can try again."),
    ])


def inference_prompt(cfg: OrahConfig, tools: Sequence[Any], plan: str,
                     library_hits: Sequence[Any]) -> str:
    return "\n\n".join([
        ("You control a real robot arm through tools. This is an inference attempt: solve the "
        "task now using the saved skills from the library. The code kernel is fresh; import "
        "skills with `from orah_lib import name` in run_python. Call `finish` with a short "
        "summary when done (or when you cannot continue); a judge then checks the scene."),
        "## Plan written during exploration\n" + plan,
        format_hits(library_hits),
        _robot_frame(cfg),
        _cameras(cfg),
        CODE_API,
        _tools(tools),
    ])
