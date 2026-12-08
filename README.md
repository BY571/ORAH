# ORAH

**Open Robot Agent Harness.** ORAH lets an LLM agent control an SO-101 arm. The agent sees through your cameras, moves the arm (every move is safety checked), writes and runs Python, and keeps a library of skills between runs. Follow and steer it from a web dashboard (`orah run`), or connect a coding agent such as Claude Code over MCP. It works with Claude or GPT over the API, or with a local model.

## Quick start

You need an SO-101 follower arm, two USB webcams (wrist and overview), Linux, Python 3.12+ and [uv](https://docs.astral.sh/uv/).

**Before you start**

- The arm is plugged in by USB and its power supply is on.
- Both cameras are plugged in: the wrist camera sits on the gripper, the overview camera sees the table.
- A lerobot calibration file, if you already calibrated the arm with lerobot. It lives in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`. Setup finds it there; if you have none, setup walks you through calibrating by hand.
- A model: an Anthropic or OpenAI API key, or a local model server (see *Models* below).

```bash
git clone https://github.com/BY571/ORAH.git orah && cd orah
uv sync && source .venv/bin/activate   # needed in every new terminal
cp .env.example .env                 # then add your API keys (not needed with a local model)

orah setup       # arm port, cameras, calibration, workspace, model
orah doctor      # repeat until every line says ok
orah run         # starts the daemon and the dashboard and opens it; Ctrl+C stops it all
```

In the dashboard pick the model, press **Baseline**, then **Start run**. The baseline task is *pick up the green cube*. Put a small green cube in view of the arm first.

<details>
<summary>Setup details and doctor fixes</summary>

- **Arm port:** setup lists the USB ports. Not sure which is the arm? Type `d`: unplug the arm when asked, plug it back in, and setup picks the port that appeared.
- **Cameras:** setup shows one picture with every camera, each with a big number and its name, so you pick the wrist and overview camera by what you see (type `r` to retake it, for example after moving the gripper). Then it shows each chosen camera; pick a rotation until it matches its rule:
  - *wrist:* the gripper jaws are at the bottom of the image.
  - *overview:* the robot and the whole table area it works on are well visible, and the image looks upright to you.
- **Model:** pick `l` to add a local model server. Claude and GPT are built in either way and need only their key in `.env`.
- **Calibration:** setup lists the lerobot calibration files it finds (in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`, or under `HF_LEROBOT_CALIBRATION` if you set it); pick one by number and its name becomes the robot id. Or calibrate by hand with torque off (support the arm), or type the path of a file.
- **Go back:** type `b` at any prompt to return to the previous step. Nothing is written until you say yes to the summary at the end.
- **Workspace:** where the gripper tip may go: a reach from the base in cm (12 to 35) and how far the base may turn in degrees (60 each way). The tip always stays above the table. Enter accepts these defaults; `c` changes the numbers, `p` shows a picture from above, and with a calibration chosen `t` teaches it by moving the arm by hand.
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

  Every move returns `done`, `rejected` (with a reason), `stopped`, `watchdog` or `error`. A move returns once the servos have come to rest (at most 1 s after its last waypoint), so its final joints and tip are where the arm stopped. Under load the servos stop a degree or two short of their goal; after settling, each arm joint still off by more than 0.5° is commanded past its target by that error (at most 4°, twice, never the gripper, and only with commands inside the safety envelope). In agent code, a cell whose moves were not all `done` ends with a line saying how many and why.
</details>

## How a run works

1. **Explore.** The agent looks around, learns how commands move the arm, writes and tests code, and saves skills. It keeps its findings in notes, its memory beyond the context: every few turns it gets its notes back, and the budget line reminds it when it has not written one for a while. You can send it messages from the dashboard. When it thinks it can solve the task, it asks for inference with a plan.
2. **You accept.** Reset the scene, then **Accept**, or **Reject** with a note for the agent.
3. **Inference.** A fresh context and a fresh kernel. Only what the agent saved to the library carries over.
4. **Judging.** By you, by a critic model looking at fresh camera images, or both.
5. **Solved** ends the run. Otherwise it goes back to explore with the reasons.

Explore and inference are timed separately and stored in each run's `meta.json`. The dashboard history compares runs of the same task, so you can see whether a change helped.

<details>
<summary>Dashboard, and running parts separately</summary>

The dashboard streams the conversation with the agent: prompts, its thinking (live), its words, tool calls, results and camera images. A second tab shows the event log. Above it: phase, timers, tokens, tool calls and library size. The task panel picks the model for the next run (one without its key is listed with the variable to add to `.env`); the choice is stored with the run, so the history compares models. Below the conversation, a box to message the agent; it reads the message at its next turn, and messages during inference are recorded, since that attempt had help. On the left: **Resume**, **Move home**, **Relax** (asks you to support the arm), **End run**, and the history per task. The gear switches color themes.

`orah run` asks whether to reuse the library of saved skills and notes or start fresh (the old one is archived in `library-archive/`, never deleted); skip the question with `--library reuse` or `--library fresh`. Name it with `--library-name opus-grasp`: the name stays on its archive, `orah library list` shows every library (skills, notes, whether a plan is kept) and `orah library load opus-grasp` makes an archived one current again (the current one is archived first). The **mode** picker next to the model picker chooses how a run starts: *explore* (the agent works the task out and requests attempts) or *inference* (no exploring: one judged attempt in a fresh kernel, from the saved library and the last plan the agent wrote with `request_inference`, which is kept in the library). Every inference attempt, in either mode, is execution only: the library is read only (no `save_skill` or `save_note`), so attempts on the same library start from the same skills and can be compared. The inference box counts the current attempt's time and tokens, and each verdict records its attempt's tokens, so a trace shows what every attempt cost; the run totals are never reset. **Save reasoning trace** in the dashboard (or *trace* in the history) downloads a run's full conversation as Markdown: prompts, the model's thinking, its words, tool calls and results. For benchmarks, `--max-tokens 10M` caps the whole run (input plus output, explore and inference); at the limit the run ends as not solved, and the limit is stored with its timing. It also takes `--agent`, `--critic-agent`, `--explore-steps` (default 80, the run pauses for you at the limit) and `--max-steps` (default 40 per inference attempt); with `--max-tokens` both turn limits are off unless you set them, so tokens are the only budget.

For development, each part also runs on its own: `orahd` (the daemon that owns the arm and cameras), `orah dashboard` (uses a running `orahd`, or starts one), and `orah task "stack the red block on the blue block" --judge both` (one run in the terminal, no dashboard).
</details>

<details>
<summary>Claude Code and other MCP clients</summary>

With `orahd` running:

```bash
claude mcp add orah -- orah mcp     # or the full path: /path/to/orah/.venv/bin/orah mcp
```

The client gets the same tools as ORAH's own agent, plus `start_run` and `end_run` to open and close a logged run. The explore and inference phases belong to `orah run`.

Claude Code has a shell, so stop it from clearing your stops. Add this to `.claude/settings.json`:

```json
{ "permissions": { "deny": ["Bash(orah resume:*)", "Bash(orah relax:*)"] } }
```
</details>

<details>
<summary>Models: Claude, GPT, local, and switching between them</summary>

- **Built in:** `claude` (Claude Opus 5.5, adaptive thinking at effort high, summarized into the trace) and `gpt` (OpenAI GPT-6.2 Astra, `gpt-6.2-astra`, effort high, over OpenAI's Responses API: GPT-6.2 refuses tool calls on chat completions). Each needs only its key: put `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in `.env` in the ORAH folder or in `~/.config/orah/.env` (git ignored; a variable you export wins). An agent of the same name in your config replaces the built-in one, e.g. to pick another model id or `effort`.
- **Switching:** pick the model in the dashboard for each run, or `orah run --agent claude`. `orah model list` shows every model and whether its key is there; `orah model use NAME` makes one the default.
- **Local:** any server that speaks the OpenAI chat completions API with tool calls and image input works: vLLM, llama.cpp, Ollama, or a DGX Spark recipe. ORAH does not manage the server; you start it and add an agent with `kind: local` and its `endpoint` (or pick `l` in `orah setup`). Recipes per hardware are in [recipes/README.md](recipes/README.md).
- `orah model check NAME` tests listing, chat, a tool call, an image, and an image returned by a tool, for any of them.
- **Context:** Claude caches the conversation, and its token count includes the cached part, so `--max-tokens` means the same for every model. Old camera images leave the context in steps of half the image limit (12 for the API models, 6 for local ones), so between steps the start of the conversation stays the same and stays cached. For local inference we use and recommend Qwen3.8 Flash Next from MiaAI-Lab: [Qwen3.8-Flash-Next-Single-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark).
</details>

## Safety

Read this before an agent moves a real arm.

- **`orah stop`** (or Stop in the dashboard) halts the arm and holds it. The stop stays latched until **you** resume (`orah resume`, or **Resume** or **Move home** in the dashboard). The agent cannot resume.
- **`orah relax`** turns torque off and the arm goes limp. Support it first.
- **Every move is checked** against the joint limits, the table clearance and your workspace before anything moves. Joint speed and tip speed are capped.
- **Watchdog:** if a client dies mid move, the arm stops.
- When `orahd` exits, the arm keeps holding its pose. Run `orah relax` first if you want it limp.
- **The code session is not a sandbox.** Agent code runs as your user, with secrets removed from its environment; the value of any key in ORAH's environment is replaced by `[redacted NAME]` in every tool result, before the model, the transcript, the dashboard or a trace sees it. Stay near the arm and only run models you trust.

<details>
<summary>More on safety and networking</summary>

- Moves starting outside the envelope are allowed only on a path back toward it, at reduced speed.
- Slow capped moves can take a while; give `run_python` a `timeout_s` long enough, because a cell timeout stops the arm.
- `orahd` (port 8765) and the dashboard (8766) bind to `127.0.0.1` and refuse requests from other web pages. Binding another address (`--host`) exposes them without authentication; do that only on a trusted network, and point every client at it with `daemon.host` or `ORAH_URL`.
</details>

<details>
<summary>Config reference</summary>

Start from [examples/config.example.yaml](examples/config.example.yaml). Unknown keys are rejected.

- **`agents`**: named models (`kind: api|local`, `provider: anthropic|openai|openai_compat` (openai: OpenAI's own models over the Responses API; openai_compat: any chat completions server), `model`, `key_env` or `endpoint`; optional `timeout_s`, `max_tokens`, `max_images_in_context`, `temperature` (openai_compat), `tool_images` (openai_compat: `inline` puts camera images inside the tool message, the layout of the Qwen chat templates and TRL; `user_message` puts them in a user message after it, for servers that reject images in tool messages; default `inline` for local agents, `user_message` for api agents), `effort` (anthropic: low to max; openai: low, medium, high), `extra_body`). `claude` and `gpt` are built in. `default_agent` picks one.
- **`robot`**: `backend` (`lerobot` or `fake`), `port`, `robot_id`, `calibration_dir`, `workspace` (`radius`: reach in metres from the base's turning axis at the table, `angle`: turn in degrees; or a box of x, y, z ranges in metres), `table_z`, `table_margin`, `max_joint_speed_dps` (60), `max_ee_speed_mps` (0.10), `home`, `joint_offsets`.

  `joint_offsets` (degrees per arm joint, at most 15) corrects a joint whose zero sits off the model's even after a careful calibration: lerobot puts each zero midway between the joint's hard stops, and on some builds that is a few degrees from the URDF's zero. The symptom is a tip that is placed lower or higher the farther the arm reaches. To measure it, relax the arm and rest the fixed jaw's tip on the table in many poses (near and far, wrist bent different ways): the computed tip height should be the same in every pose, and an offset that makes it so (with `table_z` set to that height) is the correction.
- **`cameras`**: named cameras with `device`, `width`, `height`, `fps`, `rotation`, `fourcc`.
- **`compute`**: extra machines (Jetson, eGPU). Shown to the agent.
- **`daemon`**: `host`, `port`, `heartbeat_timeout_s`.

Data lives in `~/.local/share/orah/`: `runs/` (one folder per run with `meta.json`, `events.jsonl`, frames and transcripts), `library/` (skills as Python, notes as Markdown, editable by hand; `plan.md` is the latest inference plan, `library.json` its name), `library-archive/` (libraries set aside with `--library fresh`), `calibration/`. Override with `ORAH_CONFIG` and `ORAH_DATA_DIR`.
</details>

## License

Apache 2.0.
