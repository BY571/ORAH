# ORAH

ORAH (Open Robot Agent Harness) lets an LLM agent control an SO-101 arm: it sees through your cameras, moves the arm with commands checked for safety, writes and runs Python, and keeps a library of skills and notes between runs. You can drive it with an API model through `orah run` or the web dashboard, or connect a coding agent such as Claude Code over MCP.

## Set up

You need an SO-101 follower arm, two USB webcams (one on the wrist, one overview), Linux, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/). The default agent is an Anthropic model, so you also need an `ANTHROPIC_API_KEY`.

1. **Install from a clone.**

   ```bash
   git clone <repository url> orah
   cd orah
   uv sync
   source .venv/bin/activate     # puts orah and orahd on your PATH
   orah --version
   ```

2. **Run `orah setup`.** It is a short interactive wizard and moves nothing except during the calibration you do by hand. It asks for:
   - the follower arm's serial port (picked from the ports it finds, or typed) and a robot id that names the calibration file;
   - a wrist camera and an overview camera (picked from `/dev/v4l/by-id`, or a typed device path). For each camera it saves a frame, opens it in your image viewer and asks whether the image is upright. If not, you give a rotation (0, 90, 180 or -90) and it shows a new frame, until the picture is right;
   - calibration: import an existing lerobot calibration file, calibrate now (you move the arm by hand with torque off, so support it), or skip;
   - the workspace box, the volume the gripper tip may enter, in meters in the robot base frame (x forward, y left, z up);
   - the Anthropic model id for the default agent.

   It writes `~/.config/orah/config.yaml` (or the path in `ORAH_CONFIG`, or the file you pass with `--config`). Setup refuses to run while `orahd` is running, because the daemon owns the arm and cameras.

3. **Set your API key and run `orah doctor`.**

   ```bash
   export ANTHROPIC_API_KEY=...
   orah doctor
   ```

   Doctor checks the config, the arm port, the arm connection, the calibration file, a frame from each camera, that the home pose lies inside the safety envelope, each agent's key or endpoint, and that the library folder is writable. It never moves the arm. Fix what it reports and run it again until every line says `ok`. A `warn` line (for example an unreachable local model endpoint) does not make it fail.

4. **Start the daemon** in its own terminal and leave it running:

   ```bash
   orahd
   ```

   `orahd` opens the arm and cameras and serves the hardware API on `127.0.0.1:8765`. It refuses to start if another program (lerobot teleoperation, for instance) holds the serial port.

5. **Make a first safe test move.** Keep one hand near the arm and a second terminal ready for `orah stop`. A small, slow joint move is enough:

   ```python
   from orah import Robot, Cameras

   robot = Robot()
   print(robot.joints())
   print(robot.move_joints(shoulder_pan=10, speed=0.3).status)   # "done"
   print(robot.home().status)
   print(Cameras().names())
   ```

   Run it with `python`. Every move blocks until it ends and returns a result whose `status` is `done`, `rejected` (the safety checks said no, `reason` tells why), `stopped` or `watchdog`.

6. **Open the dashboard** in a third terminal, then browse to <http://127.0.0.1:8766>:

   ```bash
   orah dashboard
   ```

7. **Run the baseline.** In the dashboard press **Baseline** and then **Start run**, or from a terminal run `orah run baseline`. The baseline task is "place the green cube in the grey bin". Put a green cube and a grey bin in view of the arm first. It gives you a number to compare against as ORAH or your model changes.

## How a run works

A run has two phases, and each is timed.

1. **Explore.** The agent works however it likes: it looks through the cameras, works out how commands move the arm, writes and tests code, and saves skills and notes to the library. When it believes it can solve the task, it calls `request_inference` with a plan.
2. **Awaiting acceptance.** The agent pauses. You reset the scene (put the cube back, empty the bin) and then accept, or reject with a note that goes back to the agent as a message. Every inference attempt needs your accept, so a run never loops through attempts unattended.
3. **Inference.** The attempt starts with a fresh model context that holds only the task, the agent's plan and the library entries, and with a restarted code kernel, so only saved skills carry over. What the agent did not save, it does not have. `request_inference` is not available here. The attempt ends when the agent calls `finish`.
4. **Judging.** `--judge human` asks you (solved, not solved or unsure, plus an optional note). `--judge critic` has a model look at fresh camera images and the robot state. `--judge both` does both. The verdict, with its reasons, is recorded.
5. **After the attempt.** If it was solved, the run ends. If not, the run returns to explore with the verdict and reasons added to the conversation, and the agent may request inference again. You can end the run at any time.

Explore turns are capped (`--explore-steps`, default 80 per segment). At the cap the run pauses and you choose to continue or end. An inference attempt is capped by `--max-steps` (default 40).

**Timing.** Wall clock time is recorded per phase. Explore time excludes the time spent waiting for your acceptance and for judging. The summary sits in the run's `meta.json` at `verdict.timing`:

```json
"timing": {
  "explore_s": 212.4,
  "first_request_s": 198.0,
  "attempts": [{"inference_s": 31.7, "solved": true}]
}
```

`first_request_s` is the time to the first inference request. The dashboard history lists these for past runs of the same task, which is how you see whether a change helped.

## Dashboard

`orah dashboard` serves a local page on `http://127.0.0.1:8766` and hosts the same run engine as `orah run`. It needs `orahd` running. The page has:

- a task box with a **Baseline** shortcut, a judge selector (human, critic, both) and **Start run**;
- a timeline of what the agent does: its short reasoning, camera thumbnails, code it ran (collapsed) with the result, moves, saved skills and notes, and the inference request;
- the current phase and the explore and inference timers;
- **Accept** and **Reject** (with a note) while a run waits for you, and the buttons to give the verdict when a human judges;
- **Stop**, **Resume** and **End run**;
- a history of past runs per task: explore time, inference time, attempts and success.

Options: `--agent`, `--critic-agent`, `--max-steps`, `--explore-steps`, `--host`, `--port`, `--config`. See [Safety](#safety) before changing `--host`.

## `orah run`

The same run engine from the terminal. The task is text or a preset name (`baseline`):

```bash
orah run baseline
orah run "stack the red block on the blue block" --judge both
orah run baseline --agent qwen-spark --critic-agent claude
```

| Option | Meaning |
|---|---|
| `--agent NAME` | Agent from the config (default: `default_agent`). |
| `--judge human\|critic\|both` | Who judges an attempt (default `human`). |
| `--critic-agent NAME` | Agent that acts as critic (default: the acting agent). |
| `--max-steps N` | Model turns per inference attempt (default 40). |
| `--explore-steps N` | Model turns per explore segment (default 80). |
| `--config PATH` | Config file. |

The terminal asks you to accept, reject or end when the agent requests inference, to judge when an attempt finishes, and to continue when the step limit pauses the run. `Ctrl+C` stops the arm and ends the run. The final line names the run folder.

## Claude Code and other MCP clients

Start `orahd`, then register ORAH's tools with Claude Code:

```bash
claude mcp add orah -- orah mcp
```

If `orah` is not on the PATH that Claude Code sees, use the full path to it, for example `/path/to/orah/.venv/bin/orah mcp`. Any MCP client can use the same stdio command. The client gets the same tools as ORAH's own loop (observe, robot_state, move_joints, move_to, move_delta, gripper, home, stop, run_python, list_compute, search_library, read_entry, save_skill, save_note, finish), plus `start_run` and `end_run`. MCP has no session boundary of its own, so the client calls `start_run` with a task to open a logged run and `end_run` when done. Calls made before `start_run` go to the daemon's session log.

The explore and inference phases belong to `orah run` and the dashboard. An MCP client works in one continuous session.

If the arm is stopped, `start_run` refuses until you run `orah resume`. The client cannot clear a stop (see below).

## Safety

Read this before you let an agent move a real arm.

**Stop, hold, relax.**
- **Stop** halts the arm at once and holds it with torque on, where it stopped. It stays latched. `orah stop`, the dashboard's Stop button and the agent's `stop` tool all do this.
- **Relax** turns torque off and the arm goes limp. Support the arm by hand first. `orah relax`.
- **Resume** clears a stop so moves are accepted again. Only you can do it: `orah resume`, or Resume in the dashboard. The agent cannot. Its `stop` tool says so, and after calling it the agent cannot move again in that run. Continuing a paused run and resuming the arm are separate acts in the dashboard.
- When `orahd` exits, it leaves the arm holding with torque on. It does not drop the arm. Use `orah relax` if you want it limp.

**Checks on every move.** Joint limits (the intersection of the SO-101 model's limits and your calibration), the table, your workspace box and speed caps (`max_joint_speed_dps`, `max_ee_speed_mps`) are checked before and during a move. A move that breaks them is rejected with a reason and the arm does not move. A start outside the envelope is allowed only on a path that moves back toward it, at reduced speed.

**Watchdog.** Clients send heartbeats while a move is running. If they stop (a crashed client, a dropped connection), the arm stops and the stop latches until you resume. The timeout is `daemon.heartbeat_timeout_s`.

**Network.** `orahd` and the dashboard bind to `127.0.0.1`. A web page open in your browser cannot command the arm: orahd rejects any request that carries an Origin header or a Host that is not loopback, and the dashboard accepts only requests from its own page. To reach them from another machine you must pass an explicit address other than loopback, as in `orahd --host 192.168.1.20` or `orah dashboard --host 192.168.1.20` (or set `daemon.host`). ORAH has no authentication, so do that only on a network you trust.

**The code session is not a sandbox.** `run_python` executes the agent's code on your machine, as your user. ORAH starts it in a scratch folder under the data directory and removes secrets from its environment (every configured `key_env` and any `*_API_KEY`, `*_TOKEN`, `*_SECRET` or `*_PASSWORD` variable). Moves from that code still go through the safety checks. But the session talks to `orahd` over HTTP, and deliberately adversarial code could clear a stop or read your files. The guard against clearing a stop covers honest model code, not an attacker. Stay near the arm, keep `orah stop` within reach, and do not run models you do not trust. Real isolation (a separate OS user or a kernel sandbox) is on the roadmap.

## Config reference

`orah setup` writes a working config. For anything else, copy [examples/config.example.yaml](examples/config.example.yaml) to `~/.config/orah/config.yaml` (or point `ORAH_CONFIG` at it) and edit. Unknown keys are rejected, and every command validates the file on load.

**`agents`**: a map of names to models. `default_agent` names the one used when you give none.

| Key | Meaning |
|---|---|
| `kind` | `api` or `local`. |
| `provider` | `anthropic` or `openai_compat`. |
| `model` | Model id. |
| `key_env` | Environment variable holding the API key. Required for `api`. |
| `endpoint` | Base URL of an OpenAI compatible server. Required for `local`. |
| `runs_on` | Optional note: which machine serves the model. |
| `max_images_in_context` | Newest camera images kept in the model's context (default 6). Older ones become a note with the file path. |

**`robot`**:

| Key | Meaning |
|---|---|
| `backend` | `lerobot` for the real arm, `fake` for a simulated one with no hardware. |
| `port` | Serial port of the follower arm. |
| `robot_id` | Names the calibration file. |
| `calibration_dir` | Optional folder holding `<robot_id>.json`; `orah setup` sets it to `<data dir>/calibration`. |
| `workspace` | `x`, `y`, `z`: `[min, max]` in meters, the box the gripper tip must stay in. |
| `table_z`, `table_margin` | Table height and clearance in meters (defaults 0.0 and 0.01). |
| `max_joint_speed_dps` | Joint speed cap in degrees per second (default 60). |
| `max_ee_speed_mps` | Gripper tip speed cap in meters per second (default 0.10). |
| `home` | Joint angles in degrees for `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. Must lie inside the safety envelope; `orah doctor` checks this. |

**`cameras`**: a map of names to cameras. The names are what the agent sees (the setup wizard uses `wrist` and `overview`). Each has `backend` (`opencv` or `fake`), `device` (use `/dev/v4l/by-id/...`, which survives replugging), `width`, `height`, `fps` (defaults 640, 480, 30), `rotation` (0, 90, 180 or -90) and `fourcc` (default `MJPG`).

**`compute`**: other machines you own, such as a Jetson or an eGPU box. Each has `kind` (`jetson`, `egpu`, `local_gpu` or `remote_server`), `reach` (how to get there, for example `ssh gym1`), `use` (a list of `inference` and/or `training`) and a `description`. Compute is declared and shown to the agent (its `list_compute` tool and its prompt), but dispatching jobs to it is not supported yet.

**`daemon`**: `host` (default `127.0.0.1`), `port` (default 8765) and `heartbeat_timeout_s` (default 1.0).

**Where things live.** Config: `~/.config/orah/config.yaml`. Data: `~/.local/share/orah/`, with `runs/`, `library/`, `calibration/` and `scratch/`. Override with `ORAH_CONFIG` and `ORAH_DATA_DIR`. Clients find `orahd` through `daemon.host` and `daemon.port`, or `ORAH_URL`.

## Skill library

Agents save what they learn so later runs, and inference attempts, can use it:

- **Skills** are Python functions. The agent saves one with `save_skill` and imports it in the code session with `from orah_lib import name`. Re-import after saving, because names bound earlier keep the old function.
- **Notes** are short texts such as measured positions or lessons learned (`save_note`).
- `search_library` finds entries by keywords, `read_entry` returns the source or text. Each entry records which runs used it and whether they succeeded.

The library is plain files under `~/.local/share/orah/library/` (`skills/orah_lib/*.py`, `notes/*.md`, `index.json`). It is shared by all runs and clients, and you can read or edit it by hand.

## Run folders

Each run gets a folder `~/.local/share/orah/runs/<YYYYMMDD-HHMMSS-xxxxxx>/`:

| File | Contents |
|---|---|
| `meta.json` | Task, agent, client, start and end time, and the final `verdict` (solved, note, judge, every attempt's verdict, and `timing`). |
| `verdict.json` | The same verdict on its own. |
| `events.jsonl` | Every event in order: requests to the arm, camera frames, code cells the agent ran, phase changes, timers. |
| `frames/` | Camera frames as JPEG, `<seq>_<camera>.jpg`. |
| `transcript.jsonl` | The explore conversation. Each inference attempt has its own `transcript-attempt-N.jsonl`. Images the model saw are saved next to them as PNG. |
| `state.jsonl` | Joint state samples, when logged. |

Calls made outside a run (for instance from your own script) are logged under `runs/session/`.

## Roadmap

Not built yet:

- Local models on Spark class machines, served through OpenAI compatible endpoints. The `openai_compat` provider and `kind: local` agents exist already; what is missing is tested, documented setups.
- Compute dispatch: running inference or training jobs on the machines in `compute`.
- `orah eval`: a repeatable benchmark over a set of tasks, built on the same timing data.
- Embedding search for the skill library (today it is keyword search).
- Kernel sandboxing for the code session, to close the gap described under Safety.

## Reference papers

The research ORAH builds on (agents that control robots through code, tools and feedback) is indexed in [reference_papers/README.md](reference_papers/README.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
