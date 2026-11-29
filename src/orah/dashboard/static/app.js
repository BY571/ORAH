// ORAH run desk. Plain JS: follows /api/events (SSE), posts operator actions.
"use strict";

const BASELINE = "pick up the green cube";
const STEP_LIMIT_REASON = "explore step limit reached";
const MODEL_ERROR = "model error";
const PHASE_WORDS = {
  idle: "Idle", starting: "Starting", explore: "Explore",
  awaiting_acceptance: "Awaiting acceptance", inference: "Inference",
  judging: "Judging", paused: "Paused", done: "Done",
};
const MOVES = new Set(["move_joints", "move_to", "move_delta", "gripper", "home"]);

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
};

let run = null; // per run view state, rebuilt on every stream reset

function freshRun() {
  return {
    task: null, judge: null, runId: null, phase: "idle", ending: false, closed: false,
    step: 0, openCalls: [], attempt: 0, pauseReason: null,
    timer: { explore_s: 0, inference_s: 0, running: null, t: 0 },
    tokens: null, tools: {}, images: 0, lastIn: null,
  };
}

// ---- formatting -------------------------------------------------------------------------

function clock(s) {
  if (s === null || s === undefined || isNaN(s)) return "--";
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return String(m).padStart(2, "0") + ":" + r.toFixed(1).padStart(4, "0");
}
function secs(s) {
  if (s === null || s === undefined) return "-";
  return s < 60 ? s.toFixed(1) + " s" : clock(s);
}
function firstLines(text, n) {
  const lines = String(text || "").split("\n");
  return lines.slice(0, n).join("\n") + (lines.length > n ? "\n…" : "");
}
function short(text, n) {
  const t = String(text || "");
  return t.length > n ? t.slice(0, n) + "…" : t;
}
function fmtNum(x) {
  return typeof x === "number" ? (Math.round(x * 1000) / 1000).toString() : String(x);
}
function solvedWord(v) {
  return v === true ? "solved" : v === false ? "not solved" : "undecided";
}

// ---- timeline ---------------------------------------------------------------------------

function timeline() { return $("timeline"); }

// the agent's thinking and words, newest at the bottom, kept scrolled to the end
const CHAT_WHO = { think: "agent thinks", say: "agent says", system: "system prompt",
  user: "prompt to agent", operator: "you", call: "agent calls", result: "result" };

// follow mode: the conversation stays pinned to the newest entry until the operator scrolls
// up; scrolling back down (or the "follow" button) pins it again
let follow = true;
let autoScrolling = false;
function toBottom() {
  if (!follow) return;
  const box = $("chat");
  autoScrolling = true;
  box.scrollTop = box.scrollHeight;
  requestAnimationFrame(() => { autoScrolling = false; });
}
function setFollow(on) {
  follow = on;
  $("follow").hidden = on || !$("log-view").hidden;
  if (on) toBottom();
}

let waitTimer = null;
function stopWaiting() {
  clearInterval(waitTimer); waitTimer = null;
  const w = $("chat").querySelector(".msg.waiting");
  if (w) w.remove();
  const l = $("chat").querySelector(".msg.live");
  if (l) l.remove();
}

// the turn being written right now (reasoning or words), replaced by the final message
function showLive(live) {
  const box = $("chat");
  let msg = box.querySelector(".msg.live");
  if (!live || !live.text) { if (msg) msg.remove(); return; }
  if (!msg) {
    const w = box.querySelector(".msg.waiting");
    if (w) w.remove();
    clearInterval(waitTimer); waitTimer = null;
    msg = el("div", "msg live " + (live.kind === "text" ? "say" : "think"));
    msg.appendChild(el("span", "who label", ""));
    msg.appendChild(el("p", ""));
    box.appendChild(msg);
  }
  msg.className = "msg live " + (live.kind === "text" ? "say" : "think");
  msg.querySelector(".who").textContent = live.kind === "text" ? "agent is writing ●" : "agent is thinking ●";
  msg.querySelector("p").textContent = live.text;
  toBottom();
}

// a live "agent is thinking" bubble with a running seconds counter, until its answer lands
function startWaiting(t0) {
  stopWaiting();
  const box = $("chat");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  const msg = el("div", "msg waiting");
  msg.appendChild(el("span", "who label", "agent is thinking"));
  const dots = el("span", "dots");
  dots.append(el("i", ""), el("i", ""), el("i", ""));
  const secs = el("span", "secs", "0.0 s");
  dots.appendChild(secs);
  msg.appendChild(dots);
  box.appendChild(msg);
  toBottom();
  const start = t0 && Math.abs(Date.now() / 1000 - t0) < 600 ? t0 : Date.now() / 1000;
  waitTimer = setInterval(() => { secs.textContent = `${(Date.now() / 1000 - start).toFixed(1)} s`; }, 100);
}

function chat(kind, text, folded) {
  stopWaiting();
  const box = $("chat");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  const msg = el("div", "msg " + kind);
  const body = String(text || "").trim();
  if (folded) {  // long text (system prompt, code, results): one line, click to open
    const det = document.createElement("details");
    det.appendChild(el("summary", "who label", `${CHAT_WHO[kind] || kind} · ${short(body.split("\n")[0], 90)}`));
    det.appendChild(el("pre", "", body));
    msg.appendChild(det);
  } else {
    msg.appendChild(el("span", "who label", CHAT_WHO[kind] || kind));
    msg.appendChild(el("p", "", body));
  }
  box.appendChild(msg);
  while (box.children.length > 400) box.firstChild.remove();
  toBottom();
  return msg;
}

function clearTimeline() {
  const tl = timeline();
  tl.innerHTML = "";
  tl.appendChild(el("li", "empty", "Start a run to follow the agent here."));
  $("log-count").textContent = "";
  const box = $("chat");
  box.innerHTML = "";
  box.appendChild(el("p", "empty", "What the agent thinks and says appears here."));
  follow = true; $("follow").hidden = true;
}

function addStep(kind, tag, cls) {
  const tl = timeline();
  const empty = tl.querySelector(".empty");
  if (empty) empty.remove();
  run.step += 1;
  $("log-count").textContent = String(run.step);
  const li = el("li", "step " + (cls || ""));
  li.dataset.kind = kind;
  li.appendChild(el("span", "num", String(run.step).padStart(2, "0")));
  li.appendChild(el("span", "tag", tag));
  const body = el("div", "body");
  li.appendChild(body);
  const nearBottom = window.innerHeight + window.scrollY >= document.body.scrollHeight - 80;
  tl.appendChild(li);
  if (nearBottom && live) li.scrollIntoView({ block: "nearest" });
  return body;
}

function addDivider(text, t) {
  const tl = timeline();
  const empty = tl.querySelector(".empty");
  if (empty) empty.remove();
  const li = el("li", "divider");
  li.appendChild(el("span", "", text));
  if (t) li.appendChild(el("span", "when", new Date(t * 1000).toLocaleTimeString()));
  tl.appendChild(li);
}

function describeCall(name, args) {
  args = args || {};
  if (name === "observe") return "look" + (args.cameras ? " · " + [].concat(args.cameras).join(", ") : " · all cameras");
  if (name === "move_to") {
    let s = `move_to x ${fmtNum(args.x)} y ${fmtNum(args.y)} z ${fmtNum(args.z)}`;
    if (args.roll !== undefined) s += ` rpy ${fmtNum(args.roll)} ${fmtNum(args.pitch)} ${fmtNum(args.yaw)}`;
    return s;
  }
  if (name === "move_delta") return `move_delta dx ${fmtNum(args.dx ?? 0)} dy ${fmtNum(args.dy ?? 0)} dz ${fmtNum(args.dz ?? 0)}`;
  if (name === "move_joints") {
    const j = args.joints || {};
    return "move_joints " + Object.keys(j).map((k) => `${k} ${fmtNum(j[k])}`).join(", ");
  }
  if (name === "gripper") return `gripper ${fmtNum(args.opening)}`;
  if (name === "home") return "home";
  if (name === "save_skill") return `skill ${args.name}${args.description ? " · " + args.description : ""}`;
  if (name === "save_note") return `note ${args.name}`;
  if (name === "finish") return "finish";
  if (name === "stop") return "stop (agent)";
  const keys = Object.keys(args);
  return name + (keys.length ? " " + short(JSON.stringify(args), 120) : "");
}

function tagFor(name) {
  if (name === "observe") return "look";
  if (name === "run_python") return "code";
  if (MOVES.has(name)) return "move";
  if (name === "save_skill" || name === "save_note") return "save";
  if (name === "finish") return "finish";
  if (name === "stop") return "stop";
  return "tool";
}

let maxTokens = null;  // the run's token limit, from /api/info

function renderTech() {
  const t = run.tokens || {};
  let i = 0, o = 0;
  for (const p of ["explore", "inference"]) { i += (t[p] || {}).input || 0; o += (t[p] || {}).output || 0; }
  $("x-tokens").textContent = fmtTokens(i + o) + (maxTokens ? ` / ${fmtTokens(maxTokens)}` : "");
  $("x-context").textContent = `${fmtTokens(i)} in · ${fmtTokens(o)} out` +
    (run.lastIn === null ? "" : ` · last turn ${fmtTokens(run.lastIn)}`);
  const names = Object.entries(run.tools).sort((a, b) => b[1] - a[1]);
  const n = names.reduce((s, [, c]) => s + c, 0);
  $("x-tools").textContent = n ? `${n} (${names.map(([k, c]) => `${k} ${c}`).join(", ")})` : "0";
  $("x-images").textContent = String(run.images);
}

function onToolCall(d) {
  const a = d.args || {};
  chat("call", `${d.name}${a.code ? "\n" + a.code : Object.keys(a).length ? " " + JSON.stringify(a) : ""}`, !!a.code);
  run.tools[d.name] = (run.tools[d.name] || 0) + 1;
  renderTech();
  if (d.name === "request_inference") return; // shown by inference_requested
  const body = addStep("tool", tagFor(d.name));
  const args = d.args || {};
  if (d.name === "run_python") {
    const code = String(args.code || "");
    body.appendChild(el("div", "head", firstLines(code, 1) || "run_python"));
    const det = el("details");
    det.appendChild(el("summary", "", `code · ${code.split("\n").length} lines`));
    det.appendChild(el("pre", "", code));
    body.appendChild(det);
  } else if (d.name === "save_skill") {
    body.appendChild(el("div", "head", describeCall(d.name, args)));
    if (args.code) {
      const det = el("details");
      det.appendChild(el("summary", "", "source"));
      det.appendChild(el("pre", "", String(args.code)));
      body.appendChild(det);
    }
  } else if (d.name === "save_note") {
    body.appendChild(el("div", "head", describeCall(d.name, args)));
    if (args.text) body.appendChild(el("p", "result", short(args.text, 300)));
  } else if (d.name === "finish") {
    body.appendChild(el("div", "head", "finish"));
    if (args.summary) body.appendChild(el("p", "say", short(args.summary, 400)));
  } else {
    body.appendChild(el("div", "head", describeCall(d.name, args)));
  }
  run.openCalls.push({ name: d.name, body });
}

function frameUrl(p) {
  return `/frames/${encodeURIComponent(run.runId)}/${p.split("/").map(encodeURIComponent).join("/")}`;
}

function thumbs(images) {
  const wrap = el("div", "thumbs");
  for (const p of images) {
    const a = el("a");
    a.href = frameUrl(p); a.target = "_blank"; a.rel = "noopener";
    const img = el("img");
    img.src = frameUrl(p); img.alt = p.split("/").pop(); img.loading = "lazy";
    a.appendChild(img);
    wrap.appendChild(a);
  }
  return wrap;
}

function onToolResult(d) {
  const m = chat("result", `${d.name}: ${d.text || ""}`, (d.text || "").length > 160);
  if ((d.images || []).length && run.runId) {
    const t = thumbs(d.images);
    t.querySelectorAll("img").forEach((img) => { img.loading = "eager"; img.addEventListener("load", toBottom); });
    m.appendChild(t);
    toBottom();
  }
  if (/^save_/.test(d.name)) loadLibrary();
  run.images += (d.images || []).length;
  renderTech();
  const i = run.openCalls.findIndex((c) => c.name === d.name);
  let body;
  if (i >= 0) {
    body = run.openCalls[i].body;
    run.openCalls.splice(i, 1);
  } else {
    if (d.name === "request_inference" || d.name === "finish") return;
    body = addStep("tool", tagFor(d.name));
    body.appendChild(el("div", "head", d.name));
  }
  const text = String(d.text || "");
  const lines = MOVES.has(d.name) ? 1 : d.name === "observe" ? 2 : 4;
  if (text) body.appendChild(el("p", "result", firstLines(text, lines)));
  const images = d.images || [];
  if (images.length && run.runId) body.appendChild(thumbs(images));
}

function loadLibrary() {
  fetch("/api/library").then((r) => r.json()).then((l) => {
    $("x-library").textContent = `${l.skills} skills · ${l.notes} notes`;
  }).catch(() => {});
}

function onVerdict(d) {
  const v = d.verdict || {};
  const body = addStep("verdict", "verdict", "verdict");
  body.appendChild(el("div", "head", `Attempt ${d.attempt}: ${solvedWord(v.solved)}`));
  const parts = [`inference ${secs(d.inference_s)}`];
  if (d.tokens != null) parts.push(`${fmtTokens(d.tokens)} tokens`);
  parts.push(`judge ${v.judge || "-"}`);
  if (v.attempt_end) parts.push(v.attempt_end);
  body.appendChild(el("p", "result", parts.join(" · ")));
  const why = v.note || v.reasons;
  if (why) body.appendChild(el("p", "say", short(why, 500)));
  const critic = v.critic && v.critic.reasons;  // --judge both: the critic's side, e.g. its error
  if (critic) body.appendChild(el("p", "say", `critic: ${short(critic, 500)}`));
}

// ---- phase, timers, action panel --------------------------------------------------------

function setPhase(phase) {
  run.phase = phase;
  let word = PHASE_WORDS[phase] || phase;
  if (run.ending && !run.closed) word = "Ending…";
  $("phase").textContent = word;
  $("end").disabled = !run.task || run.closed || run.ending;
  $("start").disabled = !!run.task && !run.closed;
  $("agent").disabled = !!run.task && !run.closed;
  $("mode").disabled = !!run.task && !run.closed;
  const on = !!run.task && !run.closed;
  $("say").disabled = !on; $("say-send").disabled = !on;
  const tr = $("trace");
  tr.classList.toggle("off", !run.runId);
  if (run.runId) tr.href = `/api/trace/${encodeURIComponent(run.runId)}`;
  $("live-dot").classList.toggle("on", on);
  if (!on) stopWaiting();
}

function renderTimers() {
  const tm = run.timer;
  const now = Date.now() / 1000;
  const live = (k) => tm.running === k && !run.closed ? Math.max(0, now - tm.t) : 0;
  $("t-explore").textContent = clock(tm.explore_s + live("explore"));
  $("t-inference").textContent = clock(tm.inference_s + live("inference"));
  $("timer-explore").classList.toggle("idle", tm.running !== "explore");
  $("timer-inference").classList.toggle("idle", tm.running !== "inference");
  $("t-attempt").textContent = run.attempt ? `· attempt ${run.attempt}` : "";
  renderTokens();
}

function fmtTokens(n) {
  return n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n);
}

function renderTokens() {
  const t = run.tokens || {};
  for (const p of ["explore", "inference"]) {
    const v = t[p] || { input: 0, output: 0 };
    $(`k-${p}`).textContent = `${fmtTokens(v.input + v.output)} tokens`;
  }
  // the inference box counts the current (or last) attempt; the total of all attempts follows
  // when there was more than one
  const a = run.attemptTokens, all = t.inference || { input: 0, output: 0 };
  if (a) {
    const mine = a.input + a.output, total = all.input + all.output;
    $("k-inference").textContent = `${fmtTokens(mine)} tokens this attempt` +
      (total > mine ? ` · ${fmtTokens(total)} all attempts` : "");
  }
}

function hideAction() {
  const a = $("action");
  a.hidden = true;
  a.innerHTML = "";
}

function actionPanel(label, title) {
  const a = $("action");
  a.innerHTML = "";
  a.hidden = false;
  a.appendChild(el("div", "label", label));
  a.appendChild(el("h3", "", title));
  return a;
}

function showAcceptance(plan, seq) {
  const a = actionPanel("inference requested", "Reset the scene, then accept or reject.");
  a.appendChild(el("p", "plan", plan || "(no plan given)"));
  const note = el("textarea");
  note.rows = 2; note.placeholder = "Note for the agent (sent with Reject)";
  a.appendChild(note);
  const row = el("div", "row");
  const acc = el("button", "primary", "Accept");
  acc.type = "button";
  acc.onclick = () => post("/api/accept", { seq }, "accepted, inference starts");
  const rej = el("button", "ghost", "Reject with note");
  rej.type = "button";
  rej.onclick = () => post("/api/reject", { seq, note: note.value }, "rejected, back to explore");
  row.append(acc, rej);
  a.appendChild(row);
}

function showJudging(seq) {
  if (run.judge === "critic") {
    actionPanel(`attempt ${run.attempt}`, "The critic is judging the attempt.");
    return;
  }
  const a = actionPanel(`attempt ${run.attempt} · your verdict`, "Did the attempt solve the task?");
  if (run.task) a.appendChild(el("p", "plan", run.task));
  const note = el("textarea");
  note.rows = 2; note.placeholder = "What you saw (optional)";
  a.appendChild(note);
  const row = el("div", "row");
  const mk = (text, solved, cls) => {
    const b = el("button", cls, text);
    b.type = "button";
    b.onclick = () => post("/api/verdict", { seq, solved, note: note.value }, "verdict sent");
    return b;
  };
  row.append(mk("Solved", true, "primary"), mk("Not solved", false, "ghost"),
             mk("Unsure", null, "ghost"));
  a.appendChild(row);
}

// Continue (more explore steps) and Resume (the arm) are separate acts (R40)
// A failed model call (reason "model error: ...") is answered with Continue: the arm was not stopped
function showPaused(reason, seq) {
  const stepLimit = reason === STEP_LIMIT_REASON;
  const modelError = reason.startsWith(MODEL_ERROR);
  const a = actionPanel("paused", stepLimit ? "The agent used its explore steps."
                                  : modelError ? "The model call failed."
                                               : "The arm is stopped.");
  a.appendChild(el("p", "", stepLimit
    ? "Grant another round of explore steps, or end the run."
    : modelError
      ? `${reason}. Check the model server, then press Retry: the agent carries on from its last turn.`
      : `${reason}. Make the scene safe, then press Resume: the arm may move again and the agent carries on.`));
  const row = el("div", "row");
  const go = el("button", "primary", stepLimit ? "Continue exploring" : modelError ? "Retry" : "Resume");
  go.type = "button";
  go.onclick = stepLimit || modelError
    ? () => post("/api/continue", { seq }, "continuing")
    : () => post("/api/resume", null, "resumed");
  const end = el("button", "ghost", "End run");
  end.type = "button";
  end.onclick = endRun;
  row.append(go, end);
  a.appendChild(row);
}

// ---- event handling ---------------------------------------------------------------------

let live = false; // false while a reset replays history (no scrolling, no flashes)

function handle(ev) {
  const d = ev.data || {};
  if (ev.run_id) run.runId = ev.run_id;
  switch (ev.kind) {
    case "run":
      run.task = d.task; run.judge = d.judge;
      $("taskline").textContent = `${d.task} · judge ${d.judge}` + (d.agent ? ` · ${d.agent}` : "");
      if (d.agent) { runAgent = d.agent; if (agents.length) { $("agent").value = d.agent; showModel(d.agent); } }
      addDivider("run · " + short(d.task, 60), ev.t);
      setPhase("starting");
      break;
    case "phase": {
      const p = d.phase;
      if (p === "inference") run.attempt += 1;
      setPhase(p);
      if (p === "awaiting_acceptance") { /* panel filled by inference_requested */ }
      else if (p === "judging") showJudging(ev.seq);
      else if (p === "paused") { run.pauseReason = d.reason || "paused"; showPaused(run.pauseReason, ev.seq); }
      else hideAction();
      if (p === "done") {
        const body = addStep("over", "end", "over");
        body.appendChild(el("div", "head", `Run over: ${solvedWord(d.solved)}`));
        const tm = d.timing;
        if (tm) {
          body.appendChild(el("p", "result",
            `explore ${secs(tm.explore_s)} · first ask ${secs(tm.first_request_s)} · ` +
            `attempts ${(tm.attempts || []).length}`));
        }
        if (d.note) body.appendChild(el("p", "say", d.note));
      } else {
        const what = p === "paused" ? `paused · ${d.reason || ""}` :
          p === "inference" ? `inference · attempt ${run.attempt}` : (PHASE_WORDS[p] || p);
        addDivider(what, ev.t);
      }
      break;
    }
    case "tokens": {
      // the growth of total input since the last update is the newest turn's prompt size
      const prev = run.tokens, sum = (x) => ((x || {}).explore || {}).input + ((x || {}).inference || {}).input;
      if (!prev) run.lastIn = sum(d);
      else if (sum(d) > sum(prev)) run.lastIn = sum(d) - sum(prev);  // not the attempt reset
      run.tokens = d;
      if (d.attempt) run.attemptTokens = d.attempt;
      renderTokens();
      renderTech();
      break;
    }
    case "timer":
      run.timer = { explore_s: d.explore_s || 0, inference_s: d.inference_s || 0,
                    running: d.running, t: ev.t };
      renderTimers();
      break;
    case "thinking": chat("think", d.text); break;
    case "model_wait": if (!run.closed) startWaiting(ev.t); break;
    case "prompt": chat(d.role === "system" ? "system" : d.role === "operator" ? "operator" : "user", d.text, d.role === "system"); break;
    case "assistant_text": {
      chat("say", d.text);
      const body = addStep("say", "say");
      body.appendChild(el("p", "say", short(d.text, 600)));
      break;
    }
    case "tool_call": onToolCall(d); break;
    case "tool_result": onToolResult(d); break;
    case "inference_requested": {
      const body = addStep("ask", "ask", "ask");
      body.appendChild(el("div", "head", "requests an inference attempt"));
      body.appendChild(el("p", "plan", d.plan));
      showAcceptance(d.plan, ev.seq);
      break;
    }
    case "verdict": onVerdict(d); break;
    case "truncated": {
      const body = addStep("note", "note");
      body.appendChild(el("p", "result", `${d.dropped} earlier events are not shown (the log keeps the latest)`));
      break;
    }
    case "error": {
      const body = addStep("note", "note");
      body.appendChild(el("p", "result", d.message));
      break;
    }
    case "ending":
      run.ending = true;
      setPhase(run.phase);
      flash("ending the run…");
      break;
    case "closed":
      run.closed = true; run.ending = false;
      run.timer.running = null;
      hideAction();
      setPhase(run.phase === "done" ? "done" : run.phase);
      renderTimers();
      if (live) loadHistory();
      break;
  }
}

function connect() {
  const es = new EventSource("/api/events");
  es.addEventListener("reset", () => {
    live = false;
    run = freshRun(); renderTech();
    clearTimeline();
    hideAction();
    $("taskline").textContent = "No run in progress.";
    setPhase("idle");
    renderTimers();
    setTimeout(() => { live = true; }, 300);
  });
  es.addEventListener("live", (m) => {
    try { showLive(JSON.parse(m.data)); } catch (err) { console.error(err); }
  });
  es.addEventListener("arm", (m) => {
    try { showArm(JSON.parse(m.data)); } catch (err) { console.error(err); }
  });
  es.onerror = () => { $("armline").textContent = "dashboard · reconnecting"; };
  es.onmessage = (m) => {
    try { handle(JSON.parse(m.data)); } catch (err) { console.error(err); }
  };
}

// ---- actions ----------------------------------------------------------------------------

let flashTimer = null;
function flash(text) {
  const f = $("flash");
  f.textContent = text;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => { f.textContent = ""; }, 6000);
}

async function post(path, body, ok) {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body === null || body === undefined ? "{}" : JSON.stringify(body),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) { flash(data.detail || `failed (${r.status})`); return null; }
    if (ok) flash(ok);
    return data;
  } catch (err) {
    flash("dashboard not reachable");
    return null;
  }
}

function endRun() {
  post("/api/end", null, "ending the run…");
}

$("stop").onclick = () => post("/api/stop", null,
  "arm stopped and holding. Resume, Move home, or Relax (support the arm first)");
$("home").onclick = () => { flash("moving home…"); post("/api/home", null, "arm is home and holding"); };
// relax needs two clicks: the first one tells the operator to hold the arm
let relaxArmed = null;
$("relax").onclick = () => {
  const b = $("relax");
  if (!relaxArmed) {
    b.textContent = "Holding it? Click again";
    b.classList.add("strong");
    flash("support the arm with your hand: torque goes off and it will fall");
    relaxArmed = setTimeout(() => { relaxArmed = null; b.textContent = "Relax"; b.classList.remove("strong"); }, 5000);
    return;
  }
  clearTimeout(relaxArmed); relaxArmed = null;
  b.textContent = "Relax"; b.classList.remove("strong");
  post("/api/relax", null, "torque off: the arm is limp. Move home switches it back on");
};
$("resume").onclick = () => post("/api/resume", null, "resumed");
$("end").onclick = endRun;
$("baseline").onclick = () => { $("task").value = BASELINE; $("task").focus(); };
$("task-form").onsubmit = async (e) => {
  e.preventDefault();
  const task = $("task").value.trim();
  if (!task) { flash("type a task first"); return; }
  const res = await post("/api/runs", { task, judge: $("judge").value, agent: $("agent").value || null,
                                        mode: $("mode").value },
                         "run started");
  if (res) {
    historyTask = res.task;
    loadHistory();
  }
};
$("history-task").onchange = (e) => { historyTask = e.target.value; loadHistory(); };

// ---- arm state --------------------------------------------------------------------------

// pushed by the server (it polls orahd once a second) as `event: arm` on the stream
function showArm(arm) {
  const line = $("armline");
  arm = arm || {};
  if (arm.error) {
    line.textContent = "orahd · not reachable";
    line.classList.remove("held");
  } else if (arm.stop_latched) {
    line.textContent = `arm · stopped by ${arm.latched_by || "unknown"} · holding`;
    line.classList.add("held");
  } else {
    line.textContent = `arm · ready${arm.moving ? " · moving" : ""}`;
    line.classList.remove("held");
  }
  $("resume").classList.toggle("strong", !!arm.stop_latched);
  $("home").classList.toggle("strong", !!arm.stop_latched);
}

// ---- history ----------------------------------------------------------------------------

let historyTask = BASELINE;

async function loadHistory() {
  let data;
  try {
    data = await (await fetch("/api/history?task=" + encodeURIComponent(historyTask))).json();
  } catch (err) { return; }
  const sel = $("history-task");
  const tasks = new Set(data.tasks || []);
  tasks.add(historyTask);
  sel.innerHTML = "";
  for (const t of [...tasks].sort()) {
    const o = el("option", "", short(t, 60));
    o.value = t;
    if (t === historyTask) o.selected = true;
    sel.appendChild(o);
  }
  renderHistory(data.runs || []);
}

function inferenceOf(r) {
  const solved = (r.attempts || []).find((a) => a.solved === true);
  const last = (r.attempts || []).slice(-1)[0];
  const a = solved || last;
  return a ? a.inference_s : null;
}

function renderHistory(rows) {
  const tb = document.querySelector("#history tbody");
  tb.innerHTML = "";
  if (!rows.length) {
    const tr = el("tr");
    const td = el("td", "muted", "No runs for this task yet.");
    td.colSpan = 9;
    tr.appendChild(td);
    tb.appendChild(tr);
  }
  rows.slice().reverse().forEach((r, i) => {
    const tr = el("tr");
    const date = r.start ? new Date(r.start) : null;
    const cells = [
      String(rows.length - i).padStart(2, "0"),
      date && !isNaN(date) ? date.toLocaleDateString(undefined, { month: "short", day: "numeric" }) +
        " " + date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" }) : "-",
      secs(r.explore_s), secs(r.first_request_s), String((r.attempts || []).length),
      secs(inferenceOf(r)), r.tokens == null ? "-" : fmtTokens(r.tokens), solvedWord(r.solved),
    ];
    cells.forEach((c, j) => {
      const td = el("td", j === 7 && r.solved === true ? "res-solved" : "", c);
      tr.appendChild(td);
    });
    const td = el("td");
    const a = el("a", "trace-link", "trace");
    a.href = `/api/trace/${encodeURIComponent(r.run_id)}`;
    td.appendChild(a);
    tr.appendChild(td);
    tb.appendChild(tr);
  });
  renderTrend(rows);
}

function renderTrend(rows) {
  const box = $("trend");
  box.innerHTML = "";
  if (rows.length < 2) return;
  box.appendChild(el("div", "label chart-label", "inference time per run"));
  box.appendChild(chart(rows, inferenceOf, "dots"));
  box.appendChild(el("div", "label chart-label", "explore time per run"));
  box.appendChild(chart(rows, (r) => r.explore_s, "line"));
  const legend = el("div", "legend label");
  legend.append(el("span", "", "● solved"), el("span", "", "○ not solved"));
  box.appendChild(legend);
}

// one small chart, its own scale: "dots" marks success, "line" shows the trend
function chart(rows, value, style) {
  const W = 560, H = 96, L = 52, R = 10, T = 8, B = 18;
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  const vals = rows.map(value).filter((v) => typeof v === "number");
  const max = Math.max(1, ...vals);
  const x = (i) => L + (i * (W - L - R)) / (rows.length - 1);
  const y = (v) => T + (H - T - B) * (1 - v / max);
  const mk = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text) n.textContent = text;
    svg.appendChild(n);
    return n;
  };
  mk("line", { x1: L, y1: H - B, x2: W - R, y2: H - B, class: "axis" });
  mk("line", { x1: L, y1: T, x2: L, y2: H - B, class: "axis" });
  mk("text", { x: 0, y: T + 8 }, secs(max));
  mk("text", { x: 0, y: H - B }, "0");
  mk("text", { x: L, y: H - 4 }, "run 01");
  mk("text", { x: W - R, y: H - 4, "text-anchor": "end" }, `run ${String(rows.length).padStart(2, "0")}`);
  if (style === "line") {
    const pts = rows.map((r, i) => (typeof value(r) === "number" ? `${x(i)},${y(value(r))}` : null)).filter(Boolean);
    if (pts.length > 1) mk("polyline", { points: pts.join(" "), class: "line" });
  }
  rows.forEach((r, i) => {
    const v = value(r);
    if (typeof v !== "number") return;
    const c = mk("circle", { cx: x(i), cy: y(v), r: style === "dots" ? 4.5 : 2.5,
      class: "dot " + (style === "line" ? "solved" : r.solved === true ? "solved" : "unsolved") });
    const t = document.createElementNS(NS, "title");
    t.textContent = `run ${i + 1}: ${secs(v)}, ${solvedWord(r.solved)}`;
    c.appendChild(t);
  });
  return svg;
}

// ---- start ------------------------------------------------------------------------------

run = freshRun(); renderTech();
setPhase("idle");
renderTimers();
setInterval(renderTimers, 100);
// ---- color themes (remembered per browser) -------------------------------------------------
const THEMES = [
  ["mono", "Mono", "#0e0e0e", "#ffffff"],
  ["console", "Console", "#0d1117", "#39c5cf"],
  ["amber", "Amber", "#12100c", "#f0a83a"],
  ["mint", "Mint", "#0b1210", "#4ade80"],
  ["violet", "Violet", "#0f0d16", "#a78bfa"],
  ["light", "Light", "#f5f7fa", "#0e8f99"],
  ["custom", "Custom", "#101418", "#ff9f1c"],
];
// a custom theme is two picks, background and accent; every other color is mixed from them
const VARS = ["--bg", "--panel", "--panel-2", "--line", "--ink", "--muted", "--faint", "--accent",
  "--accent-soft", "--accent-ink"];
const hexRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const luma = ([r, g, b]) => (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(", ")})`;
function customVars(bg, accent) {
  const b = hexRgb(bg), a = hexRgb(accent);
  const ink = luma(b) < 0.5 ? [237, 237, 237] : [23, 32, 43];
  return {
    "--bg": bg, "--panel": mix(b, ink, 0.04), "--panel-2": mix(b, ink, 0.08),
    "--line": mix(b, ink, 0.17), "--ink": `rgb(${ink.join(", ")})`, "--muted": mix(b, ink, 0.6),
    "--faint": mix(b, ink, 0.38), "--accent": accent, "--accent-soft": `rgba(${a.join(", ")}, 0.13)`,
    "--accent-ink": luma(a) > 0.55 ? "#0e0e0e" : "#ffffff",
  };
}
function loadCustom() {
  try { return JSON.parse(localStorage.getItem("orah-custom")) || null; } catch (err) { return null; }
}
function applyTheme(name) {
  const root = document.documentElement;
  for (const v of VARS) root.style.removeProperty(v);
  if (name === "custom") {
    const c = loadCustom() || { bg: "#101418", accent: "#ff9f1c" };
    const vars = customVars(c.bg, c.accent);
    delete root.dataset.theme;
    for (const [k, v] of Object.entries(vars)) root.style.setProperty(k, v);
    root.style.colorScheme = luma(hexRgb(c.bg)) < 0.5 ? "dark" : "light";
    $("c-bg").value = c.bg; $("c-accent").value = c.accent;
    const sw = document.querySelector('.theme-opt[data-theme="custom"] .swatch');
    if (sw) sw.style.background = `linear-gradient(90deg, ${c.bg} 55%, ${c.accent} 55%)`;
  } else if (name === "console") delete root.dataset.theme;
  else root.dataset.theme = name;
  $("custom-row").hidden = name !== "custom";
  try { localStorage.setItem("orah-theme", name); } catch (err) { /* private window: not remembered */ }
  document.querySelectorAll(".theme-opt").forEach((b) => b.classList.toggle("on", b.dataset.theme === name));
}
(function setupThemes() {
  const box = $("themes");
  for (const [id, label, bg, accent] of THEMES) {
    const b = el("button", "theme-opt");
    b.type = "button"; b.dataset.theme = id;
    const sw = el("span", "swatch");
    sw.style.background = `linear-gradient(90deg, ${bg} 55%, ${accent} 55%)`;
    b.append(sw, el("span", "", label));
    b.onclick = () => applyTheme(id);
    box.appendChild(b);
  }
  let saved = "mono";
  try { saved = localStorage.getItem("orah-theme") || "mono"; } catch (err) { /* ignore */ }
  applyTheme(THEMES.some((t) => t[0] === saved) ? saved : "mono");
  const onPick = () => {
    try { localStorage.setItem("orah-custom", JSON.stringify({ bg: $("c-bg").value, accent: $("c-accent").value })); } catch (err) { /* ignore */ }
    applyTheme("custom");
  };
  $("c-bg").oninput = onPick;
  $("c-accent").oninput = onPick;
  $("gear").onclick = (e) => { e.stopPropagation(); $("settings").hidden = !$("settings").hidden; };
  document.addEventListener("click", (e) => {
    if (!$("settings").hidden && !$("settings").contains(e.target)) $("settings").hidden = true;
  });
})();

loadHistory();
loadLibrary();
$("chat").addEventListener("scroll", () => {
  if (autoScrolling) return;
  const box = $("chat");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
  if (atBottom !== follow) setFollow(atBottom);
});
$("follow").onclick = () => setFollow(true);

// tabs: the conversation and the event log share the big panel
function showTab(name) {
  const log = name === "log";
  $("chat").hidden = log; $("log-view").hidden = !log;
  $("tab-chat").classList.toggle("on", !log); $("tab-log").classList.toggle("on", log);
  if (log) $("follow").hidden = true; else { $("follow").hidden = follow; toBottom(); }
  try { localStorage.setItem("orah-tab", name); } catch (err) { /* ignore */ }
}
$("say-form").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("say").value.trim();
  if (!text) return;
  const ok = await post("/api/say", { text }, "sent: the agent reads it at its next turn");
  if (ok) $("say").value = "";
};
$("tab-chat").onclick = () => showTab("chat");
$("tab-log").onclick = () => showTab("log");
try { showTab(localStorage.getItem("orah-tab") === "log" ? "log" : "chat"); } catch (err) { showTab("chat"); }
// remember whether the history is open
try { $("history-panel").open = localStorage.getItem("orah-history-open") === "1"; } catch (err) { /* ignore */ }
$("history-panel").addEventListener("toggle", () => {
  try { localStorage.setItem("orah-history-open", $("history-panel").open ? "1" : "0"); } catch (err) { /* ignore */ }
});
connect();
// the model picker: every agent in the config (Claude and GPT built in); one without its key
// is listed but disabled, with the variable to add to .env
let agents = [];
let runAgent = null;  // the agent of the run on screen, from its "run" event
function showModel(name) {
  const a = agents.find((x) => x.name === name);
  $("x-model").textContent = a ? `${a.model} · ${a.kind} · agent ${a.name}` : `agent ${name || "?"} not configured`;
  $("x-model").title = a ? a.where || "" : "";
}
function fillAgents(d) {
  agents = d.agents || [];
  let pick = runAgent || d.default;
  try {
    const saved = localStorage.getItem("orah-agent");
    if (agents.some((a) => a.name === saved && a.ready)) pick = saved;
  } catch (err) { /* ignore */ }
  const sel = $("agent");
  sel.textContent = "";
  for (const a of agents) {
    const o = el("option", "", a.ready ? `${a.name} · ${a.model}` : `${a.name} · no key: add ${a.key_env} to .env`);
    o.value = a.name;
    o.disabled = !a.ready;
    sel.appendChild(o);
  }
  sel.value = pick;
  showModel(pick);
}
$("agent").onchange = (e) => {
  showModel(e.target.value);
  try { localStorage.setItem("orah-agent", e.target.value); } catch (err) { /* ignore */ }
};
fetch("/api/info").then((r) => r.json()).then((i) => {
  maxTokens = i.max_tokens || null;
  renderTech();
}).catch(() => {});
fetch("/api/agents").then((r) => r.json()).then(fillAgents)
  .catch(() => { $("x-model").textContent = "unknown"; });
