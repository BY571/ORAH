# ORAH

**Open Robot Agent Harness.** ORAH lets an LLM agent control an SO-101 arm. The agent sees through your cameras, moves the arm (every move is safety checked), writes and runs Python, and keeps a library of skills between runs. Drive it from a web dashboard, from `orah run`, or connect a coding agent such as Claude Code over MCP.

## Quick start

You need an SO-101 follower arm, two USB webcams (wrist and overview), Linux, Python 3.12+ and [uv](https://docs.astral.sh/uv/).

**Before you start**

- The arm is plugged in by USB and its power supply is on.
- Both cameras are plugged in: the wrist camera sits on the gripper, the overview camera sees the table.
- A lerobot calibration file, if you already calibrated the arm with lerobot. It lives in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`. Setup finds it there; if you have none, setup walks you through calibrating by hand.
- An Anthropic API key: [console.anthropic.com](https://console.anthropic.com), Settings, API keys.

```bash
git clone https://github.com/BY571/ORAH.git orah && cd orah
uv sync && source .venv/bin/activate   # needed in every new terminal
export ANTHROPIC_API_KEY=...

orah setup       # arm port, cameras, calibration, workspace
orah doctor      # repeat until every line says ok
orahd            # terminal 1: owns the arm and cameras, keep it running
orah dashboard   # terminal 2: open http://127.0.0.1:8766
```

In the dashboard press **Baseline**, then **Start run**. The baseline task is *place the green cube in the grey bin*. Put both in view of the arm first.

<details>
<summary>Setup details and doctor fixes</summary>

- **Arm port:** setup lists the USB ports. Not sure which is the arm? Type `d`: unplug the arm when asked, plug it back in, and setup picks the port that appeared.
- **Cameras:** setup shows one picture with every camera, each with a big number and its name, so you pick the wrist and overview camera by what you see (type `r` to retake it, for example after moving the gripper). Then it shows each chosen camera; pick a rotation until it matches its rule:
  - *wrist:* the gripper jaws are at the bottom of the image.
  - *overview:* the robot and the whole table area it works on are well visible, and the image looks upright to you.
- **Calibration:** setup lists the lerobot calibration files it finds (in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`, or under `HF_LEROBOT_CALIBRATION` if you set it); pick one by number and its name becomes the robot id. Or calibrate by hand with torque off (support the arm), or type the path of a file.
- **Go back:** type `b` at any prompt to return to the previous step. Nothing is written until you say yes to the summary at the end.
- **Workspace:** where the gripper tip may go, a slice of a ring around the base's turning axis: how near and how far in cm from that axis (12 to 35), how far the base may turn in degrees (0 straight ahead, positive = the robot's left, -60 to 60), and the height in cm above the table (0 to 30). Setup draws it from above and from the side and redraws it after each answer. With a calibration chosen, type `t` to teach it by hand instead: the arm goes limp, you move the tip to the edges of the area you want pressing Enter at each, and setup proposes the numbers.
- **Config** is written to `~/.config/orah/config.yaml`. Setup refuses to run while `orahd` is running.
- **Doctor fixes:**
  - *port not found*: check the cable, `ls /dev/ttyACM*`, and join the `dialout` group;
  - *port busy*: close lerobot teleoperation or another `orahd`;
  - *camera fails*: use the `/dev/v4l/by-id/...` path;
  - *home outside envelope*: edit `robot.home`.
- **First test move** (keep a hand near the arm and `orah stop` ready):

  ```python
  from orah import Robot
  robot = Robot()
  print(robot.move_joints(shoulder_pan=10, speed=0.3).status)   # done
  print(robot.home().status)
  ```

  Every move returns `done`, `rejected` (with a reason), `stopped`, `watchdog` or `error`.
</details>

## How a run works

1. **Explore.** The agent looks around, learns how commands move the arm, writes and tests code, and saves skills. When it thinks it can solve the task, it asks for inference with a plan.
2. **You accept.** Reset the scene, then **Accept**, or **Reject** with a note for the agent.
3. **Inference.** A fresh context and a fresh kernel. Only what the agent saved to the library carries over.
4. **Judging.** By you, by a critic model looking at fresh camera images, or both.
5. **Solved** ends the run. Otherwise it goes back to explore with the reasons.

Explore and inference are timed separately and stored in each run's `meta.json`. The dashboard history compares runs of the same task, so you can see whether a change helped.

<details>
<summary>Dashboard and <code>orah run</code></summary>

The dashboard shows a timeline of what the agent does (reasoning, camera images, code and results, moves, saved skills), the phase and timers, the gate buttons, **Stop**, **Resume**, **End run**, and the history per task.

The same engine runs in the terminal:

```bash
orah run baseline
orah run "stack the red block on the blue block" --judge both
```

| Option | Meaning |
|---|---|
| `--agent NAME` | Agent from the config |
| `--judge human\|critic\|both` | Who judges (default `human`) |
| `--critic-agent NAME` | Agent used as critic |
| `--explore-steps N` | Turns per explore segment (default 80); at the limit the run pauses for you |
| `--max-steps N` | Turns per inference attempt (default 40) |
</details>

<details>
<summary>Claude Code and other MCP clients</summary>

With `orahd` running:

```bash
claude mcp add orah -- orah mcp     # or the full path: /path/to/orah/.venv/bin/orah mcp
```

The client gets the same tools as ORAH's own agent, plus `start_run` and `end_run` to open and close a logged run. The explore and inference phases belong to the dashboard and `orah run`.

Claude Code has a shell, so stop it from clearing your stops. Add this to `.claude/settings.json`:

```json
{ "permissions": { "deny": ["Bash(orah resume:*)", "Bash(orah relax:*)"] } }
```
</details>

<details>
<summary>Local models</summary>

Any server that speaks the OpenAI chat completions API with tool calls and image input works: vLLM, llama.cpp, Ollama, or a DGX Spark recipe. ORAH does not manage the server; you start it and add an agent with `kind: local` and its `endpoint` (or pick `l` in `orah setup`). `orah model check NAME` then tests listing, chat, a tool call and an image. Recipes per hardware are in [recipes/README.md](recipes/README.md). For local inference we use and recommend Qwen3.8 Flash Next from MiaAI-Lab: [Qwen3.8-Flash-Next-Single-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark).
</details>

## Safety

Read this before an agent moves a real arm.

- **`orah stop`** (or Stop in the dashboard) halts the arm and holds it. The stop stays latched until **you** run `orah resume`. The agent cannot resume.
- **`orah relax`** turns torque off and the arm goes limp. Support it first.
- **Every move is checked** against the joint limits, the table clearance and your workspace before anything moves. Joint speed and tip speed are capped.
- **Watchdog:** if a client dies mid move, the arm stops.
- When `orahd` exits, the arm keeps holding its pose. Run `orah relax` first if you want it limp.
- **The code session is not a sandbox.** Agent code runs as your user, with secrets removed from its environment. Stay near the arm and only run models you trust.

<details>
<summary>More on safety and networking</summary>

- Moves starting outside the envelope are allowed only on a path back toward it, at reduced speed.
- Slow capped moves can take a while; give `run_python` a `timeout_s` long enough, because a cell timeout stops the arm.
- `orahd` (port 8765) and the dashboard (8766) bind to `127.0.0.1` and refuse requests from other web pages. Binding another address (`--host`) exposes them without authentication; do that only on a trusted network, and point every client at it with `daemon.host` or `ORAH_URL`.
</details>

<details>
<summary>Config reference</summary>

Start from [examples/config.example.yaml](examples/config.example.yaml). Unknown keys are rejected.

- **`agents`**: named models (`kind: api|local`, `provider: anthropic|openai_compat`, `model`, `key_env` or `endpoint`; optional `timeout_s`, `max_tokens`, `temperature`, `extra_body`). `default_agent` picks one.
- **`robot`**: `backend` (`lerobot` or `fake`), `port`, `robot_id`, `calibration_dir`, `workspace` (a sector around the turning axis: `radius` in metres, `angle` in degrees, `z` in metres; or a box of x, y, z ranges in metres), `table_z`, `table_margin`, `max_joint_speed_dps` (60), `max_ee_speed_mps` (0.10), `home`.
- **`cameras`**: named cameras with `device`, `width`, `height`, `fps`, `rotation`, `fourcc`.
- **`compute`**: extra machines (Jetson, eGPU). Shown to the agent; dispatch is not built yet.
- **`daemon`**: `host`, `port`, `heartbeat_timeout_s`.

Data lives in `~/.local/share/orah/`: `runs/` (one folder per run with `meta.json`, `events.jsonl`, frames and transcripts), `library/` (skills as Python, notes as Markdown, editable by hand), `calibration/`. Override with `ORAH_CONFIG` and `ORAH_DATA_DIR`.
</details>

## Roadmap

Dispatching jobs to extra compute, an `orah eval` benchmark, embedding search for the library, and a sandboxed code session.

Related research is listed in [reference_papers/](reference_papers/README.md). License: Apache 2.0.
