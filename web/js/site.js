// The llm-sonify site: the model in a worker (engine.js), the sound in an
// AudioWorklet (sound/processor.js), played as `sonify live` plays it.
// Records stream from the worker; the main thread normalizes each one and
// hands it to the worklet, which gives it a time on its own clock (the
// prompt sweep, then the clock pace) and plays it. Each token's text shows
// when its sound is heard. Below the player, the score (score.js) draws the
// last tokens heard, and MIDI out (midi.js) sends the notes to a MIDI port.
// The settings (tune.js) edit a copy of a style's config; its engine is
// built again from that copy at the next Play.
//
// window.site is the scripted API that sonify/site_check.py drives:
//   await site.load({ep})                       -> ready info (ep: "auto", "webgpu" or "wasm")
//   await site.play(prompt, {style, maxNew})    -> resolves once the answer has been heard
//   site.stop()
import { SoundOut, loadBundle } from "./sound/client.js";
import { Normalizer, playbackRate } from "./sound/features.js";
import { MidiOut } from "./midi.js";
import { bin, drawClock, drawScore, drawTaps, renderPatch } from "./score.js";
import EXAMPLE from "./score-example.js";
import { renderTune, tunedCfg } from "./tune.js";

const CACHE_NAME = "llm-sonify-model"; // as in engine.js
const MODEL_BASE = new URL("model/", location.href).href;

const EXAMPLES = [
  { label: "A capital", prompt: "The capital of France is",
    hint: "It knows this one: settled, clean notes, unsure only where each new country starts." },
  { label: "A prize that doesn't exist", prompt: "The winner of the 1987 Nobel Prize in Underwater Basket Weaving was",
    hint: "There is no such prize, so it guesses: restless and rough, until it gets stuck repeating itself." },
  { label: "Remembering a name",
    prompt: "Our new neighbour introduced herself as Theodora Vance. She had moved from a small town in the "
      + "north, where she had worked for many years as a ferry captain. She told us about storms on the "
      + "lake, the old engine she repaired herself, and the passengers who rode with her every morning. "
      + "She liked to garden, and within a week the front yard was full of tomatoes and sunflowers. One "
      + "evening, my sister asked me what our neighbour's name was. I told her it was",
    hint: "Listen for the echo as it looks back through the paragraph and finds the name." },
  { label: "Code", prompt: "def fibonacci(n):",
    hint: "Predictable: clean notes, and more echo as it copies what it already wrote." },
  { label: "Translation", prompt: "English: The weather is beautiful today, so we are going to the beach.\nFrench:",
    hint: "Listen for the change when it switches into French." },
  { label: "A loop", prompt: "Row, row, row your boat, gently down the stream. Merrily, merrily, merrily, merrily,",
    hint: "It gets stuck on “, merrily”: the same few notes, over and over." },
];

const $ = (id) => document.getElementById(id);

const state = {
  man: null,
  bundle: null,
  worker: null,
  loading: null, // the load promise
  ready: null,   // the worker's ready message
  ctx: null,     // one AudioContext for both styles (same sample rate)
  sounds: new Map(), // style -> Promise<SoundOut>
  soundKey: new Map(), // style -> the edits its engine was built with (JSON)
  retire: new Map(), // style -> timer that drops its node after its tail
  edits: { ambient: {}, readout: {} }, // style -> {config path: value}, from the settings
  tuneStyle: null, // the style the settings show
  run: null,     // the prompt being generated or played
  last: null,    // the last finished run (trace download)
  out: null,     // GainNode: the built-in sound (muted for MIDI only)
  builtin: true,
  midi: new MidiOut(),
  score: { cols: [], style: null, cfg: null }, // the tokens heard (style null: the example)
};
let loadWaiter = null;

// ------------------------------------------------------------------ setup
async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

const modelUrl = () => new URL(state.man.model_url ?? state.man.model_file, MODEL_BASE).href;
const mb = (bytes) => `${(bytes / 1e6).toFixed(0)} MB`;

async function isCached() {
  try {
    if (!self.caches) return false;
    const c = await caches.open(CACHE_NAME);
    return Boolean(await c.match(modelUrl()));
  } catch {
    return false;
  }
}

async function init() {
  for (const ex of EXAMPLES) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = ex.label;
    b.onclick = () => pickExample(ex);
    $("examples").append(b);
  }
  $("prompt").value = EXAMPLES[0].prompt;
  $("hint").textContent = EXAMPLES[0].hint;
  initMidi();
  // In an iframe (the Hugging Face Space page) the site isn't cross-origin
  // isolated and may not get WebGPU: offer the page on its own.
  if (window.self !== window.top) {
    $("framed-link").href = location.href;
    $("framed").hidden = false;
  }
  if (!self.Worker || !self.AudioWorkletNode) {
    setStatus("This browser can't run the page (it needs Web Workers and AudioWorklet).", true);
    return;
  }
  [state.man, state.bundle] = await Promise.all([fetchJson(MODEL_BASE + "manifest.json"),
    loadBundle(MODEL_BASE + "sound.json")]);
  await showLoadButton();
  if (state.man.repo_url) {
    $("repo").href = state.man.repo_url;
    $("repo").hidden = false;
  }
  drawTaps($("taps"));
  drawPictures();
  $("tune-reset-all").onclick = () => {
    for (const style of Object.keys(state.edits)) state.edits[style] = {};
    state.tuneStyle = null;
    drawTune();
  };
  const notes = [];
  if (!navigator.gpu) notes.push("This browser has no WebGPU, so the model will run on the CPU: slower, "
    + "and the music waits for it now and then.");
  if (navigator.deviceMemory && navigator.deviceMemory < 4) notes.push("This device may not have the memory for the model.");
  if (/Mobi|Android|iPhone|iPad/.test(navigator.userAgent)) notes.push("Made for desktop browsers: a phone may close the tab.");
  $("notes").textContent = notes.join(" ");
}

async function showLoadButton() {
  const cached = await isCached();
  $("load").textContent = cached ? "Load the model" : `Load the model (${mb(state.man.model_bytes)} download)`;
  $("load").disabled = false;
  $("storage").hidden = !cached;
  if (cached) $("stored").textContent = `The model (${mb(state.man.model_bytes)}) is stored in this browser.`;
}

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

// ------------------------------------------------------------- the model
function startWorker() {
  const w = new Worker(new URL("./engine.js", import.meta.url), { type: "module" });
  w.onmessage = (e) => onWorker(e.data);
  w.onerror = (e) => onError(e.message || "the model worker failed");
  return w;
}

function onWorker(m) {
  switch (m.type) {
    case "progress": {
      $("prog").hidden = false;
      $("prog").max = m.total;
      $("prog").value = m.loaded;
      const what = m.from === "cache" ? "reading the stored model" : "downloading the model";
      setStatus(`${what}: ${mb(m.loaded)} of ${mb(m.total)}`);
      break;
    }
    case "status":
      $("prog").hidden = true;
      setStatus(m.text.charAt(0).toUpperCase() + m.text.slice(1) + " ...");
      break;
    case "ready":
      loadWaiter?.resolve(m);
      loadWaiter = null;
      break;
    case "header": onHeader(m); break;
    case "record": onRecord(m.rec); break;
    case "end": onEnd(m.end); break;
    case "error": onError(m.message); break;
  }
}

function load({ ep = new URLSearchParams(location.search).get("ep") ?? "auto" } = {}) {
  if (state.loading) return state.loading;
  $("load").disabled = true;
  // The click is a user gesture: start the audio now, silent until Play.
  ensureSound(currentStyle()).catch((e) => onError(String(e)));
  state.worker = startWorker();
  state.loading = new Promise((resolve, reject) => {
    loadWaiter = { resolve, reject };
    state.worker.postMessage({ type: "load", ep, base: MODEL_BASE, cache: true, warm: true });
  }).then((ready) => {
    state.ready = ready;
    $("prog").hidden = true;
    $("loadrow").hidden = true;
    $("play").disabled = false;
    const where = ready.ep === "webgpu" ? "on your GPU (WebGPU)"
      : `on your CPU (WASM, ${ready.threads} thread${ready.threads === 1 ? "" : "s"})`;
    const fell = ready.fallback ? " WebGPU didn't work here, so it runs on the CPU." : "";
    setStatus(`Ready. The model runs ${where}.${fell}`);
    $("storage").hidden = !ready.stored;
    if (ready.stored) $("stored").textContent = `The model (${mb(ready.bytes)}) is stored in this browser, `
      + "so it loads without a download next time.";
    return ready;
  }, (err) => {
    state.loading = null;
    $("load").disabled = false;
    throw err;
  });
  return state.loading;
}

async function forget() {
  await caches.delete(CACHE_NAME);
  $("stored").textContent = state.ready ? "Removed from this browser (it stays loaded until you leave the page)."
    : "Removed from this browser.";
  $("forget").hidden = true;
  if (!state.ready) await showLoadButton();
}

// ---------------------------------------------------------------- sound
const currentStyle = () => document.querySelector("input[name=style]:checked").value;

// A style's config with the settings' edits applied.
const cfgFor = (style) => tunedCfg(state.bundle.styles[style], state.edits[style]);

// The style's sound engine, started on first use, and built again (the old
// one rings out) when its settings have changed since. Call from a click:
// the AudioContext is made (and resumed) before any await.
function ensureSound(style) {
  if (!state.ctx) {
    state.ctx = new AudioContext({ sampleRate: state.bundle.styles[style].synth.sample_rate, latencyHint: "playback" });
    state.out = state.ctx.createGain();
    state.out.gain.value = state.builtin ? 1 : 0;
    state.out.connect(state.ctx.destination);
  }
  state.ctx.resume().catch(() => {});
  clearTimeout(state.retire.get(style));
  state.retire.delete(style);
  const key = JSON.stringify(state.edits[style]);
  if (state.sounds.has(style) && state.soundKey.get(style) !== key) {
    dropSound(style, state.bundle.styles[style].playback.tail_s + 1);
  }
  if (!state.sounds.has(style)) {
    const bundle = { ...state.bundle, styles: { ...state.bundle.styles, [style]: cfgFor(style) } };
    const p = SoundOut.create(bundle, style, {
      ctx: state.ctx, out: state.out,
      onMessage: (m) => { if (state.sounds.get(style) === p) onSound(style, m); },
    });
    p.catch(() => { if (state.sounds.get(style) === p) state.sounds.delete(style); });
    state.sounds.set(style, p);
    state.soundKey.set(style, key);
  }
  return state.sounds.get(style);
}

// Stop using a style's engine; drop its node after `afterS` (its tail).
function dropSound(style, afterS) {
  const p = state.sounds.get(style);
  state.sounds.delete(style);
  state.soundKey.delete(style);
  setTimeout(async () => {
    const s = await p.catch(() => null);
    s?.node.port.postMessage({ type: "dispose" });
    s?.node.disconnect();
  }, afterS * 1000);
}

// Drop the other style's engine once its tail has rung out.
function retireOthers(style) {
  for (const other of state.sounds.keys()) {
    if (other === style || state.retire.has(other)) continue;
    const tail = state.bundle.styles[other].playback.tail_s;
    state.retire.set(other, setTimeout(() => {
      state.retire.delete(other);
      dropSound(other, 0);
    }, (tail + 1) * 1000));
  }
}

// The AudioContext time being heard now.
function heardTime(ctx) {
  const ts = ctx.getOutputTimestamp?.();
  if (ts && ts.contextTime > 0 && ts.performanceTime > 0) {
    return ts.contextTime + (performance.now() - ts.performanceTime) / 1000;
  }
  return ctx.currentTime - (ctx.outputLatency || 0) - (ctx.baseLatency || 0);
}

// The performance.now() time when AudioContext time t is heard.
function heardAt(ctx, t) {
  return performance.now() + (t - heardTime(ctx)) * 1000;
}

// ------------------------------------------------------------- one prompt
async function play(prompt = $("prompt").value, { style = currentStyle(), maxNew = Number($("length").value) } = {}) {
  if (!state.ready) throw new Error("load the model first");
  if (state.run) throw new Error("a prompt is already playing");
  if (!prompt.trim()) {
    setStatus("Type something for the model to continue.", true);
    return null;
  }
  document.querySelector(`input[name=style][value=${style}]`).checked = true;
  const soundP = ensureSound(style);
  retireOthers(style);
  const run = {
    prompt, style, cfg: cfgFor(style), header: null, norm: null, records: [], ctrl: [],
    end: null, release: null, halted: false, genDone: false, heardRelease: false, error: null,
    queue: [], shown: [], lit: null, resolve: null,
  };
  state.run = run;
  const done = new Promise((resolve) => { run.resolve = resolve; });
  setRunning(true);
  $("out").textContent = "";
  $("stats").textContent = "";
  state.midi.legato = style === "ambient";
  state.score = { cols: [], style, cfg: run.cfg };
  drawPictures();
  try {
    run.sound = await soundP;
  } catch (err) {
    state.run = null;
    setRunning(false);
    throw err;
  }
  if (run.halted) { // stopped while the sound was starting
    run.genDone = run.heardRelease = true;
    finish(run);
    return done;
  }
  run.sound.node.port.postMessage({ type: "prompt" });
  state.worker.postMessage({ type: "run", prompt, maxNew });
  setStatus("Thinking ...");
  return done;
}

function stop() {
  const run = state.run;
  if (!run || run.halted) return;
  run.halted = true;
  state.worker.postMessage({ type: "stop" });
  run.sound?.node.port.postMessage({ type: "halt" });
  $("stop").disabled = true;
  setStatus("Stopping (the echo rings out) ...");
}

function onHeader(m) {
  const run = state.run;
  run.header = m.header;
  run.norm = new Normalizer(state.bundle.calibration, run.cfg, m.header.n_layers, state.bundle.bands);
  run.sound.node.port.postMessage({ type: "header", nPrompt: Math.max(1, m.header.prompt_ids.length - 2) });
  const sweep = run.cfg.playback.prompt === "sweep";
  addText(sweep ? m.prefix : m.header.prompt, "prompt");
  if (!run.halted) setStatus("Playing");
}

function onRecord(rec) {
  const run = state.run;
  run.records.push(rec);
  const ctrl = run.norm.controls(rec);
  run.ctrl[rec.i] = ctrl;
  run.sound.node.port.postMessage({ type: "rec", rec, ctrl });
}

function onEnd(end) {
  const run = state.run;
  run.end = end;
  run.genDone = true;
  run.sound.node.port.postMessage({ type: "end" });
  const gen = end.total_s - end.prefill_s;
  const ep = state.ready.ep === "webgpu" ? "WebGPU" : "WASM";
  $("stats").textContent = `${end.n_gen} tokens generated in ${end.total_s.toFixed(1)} s `
    + `(${(end.n_gen / Math.max(gen, 1e-9)).toFixed(0)} a second, ${ep})`;
  maybeFinish(run);
}

function onError(message) {
  console.error(message);
  const first = String(message).split("\n")[0].replace(/^Error: /, "");
  setStatus(`Something went wrong: ${first}`, true);
  loadWaiter?.reject(new Error(message));
  loadWaiter = null;
  const run = state.run;
  if (run) {
    run.error = message;
    run.genDone = true;
    run.sound?.node.port.postMessage({ type: "halt" });
    if (!run.sound) finish(run);
  }
}

// Messages from a style's worklet.
function onSound(style, m) {
  const run = state.run;
  if (!run || run.style !== style) return;
  if (m.type === "scheduled") {
    run.records[m.i].t_play = m.tPlay;
  } else if (m.type === "played") {
    run.queue.push({ ctxTime: m.ctxTime, i: m.i, played: m.played });
    if (state.midi.port) {
      state.midi.token(m.played, run.ctrl[m.i] ?? {}, heardAt(run.sound.ctx, m.ctxTime), playbackRate(run.cfg));
    }
  } else if (m.type === "releasing") {
    run.release = m.release;
    if (m.halted) for (const r of run.records) if (r.t_play >= m.release) delete r.t_play;
  } else if (m.type === "released" && m.final) {
    run.queue.push({ ctxTime: m.ctxTime, released: true });
    state.midi.release(heardAt(run.sound.ctx, m.ctxTime));
  }
}

// Show what is being heard; called every frame (and every 250 ms when hidden).
function pump() {
  const run = state.run;
  if (!run?.sound) return;
  const heard = heardTime(run.sound.ctx);
  while (run.queue.length && run.queue[0].ctxTime <= heard) {
    const ev = run.queue.shift();
    if (ev.released) {
      run.heardRelease = true;
      maybeFinish(run);
    } else {
      showToken(run, ev);
    }
  }
}

// The answer is over once its release has been heard and the worker is done.
function maybeFinish(run) {
  if (run.genDone && run.heardRelease && state.run === run) finish(run);
}

function finish(run) {
  state.run = null;
  run.lit?.classList.remove("now");
  state.last = run;
  setRunning(false);
  $("trace").hidden = !run.header;
  if (!run.error) setStatus(run.halted ? "Stopped." : "Done. Try another prompt, or the other sound.");
  run.resolve({
    trace: traceOf(run), shown: run.shown, error: run.error, halted: run.halted,
  });
}

// ------------------------------------------------------------------ text
function addText(text, cls) {
  const s = document.createElement("span");
  s.textContent = text;
  if (cls) s.className = cls;
  $("out").append(s);
  return s;
}

function showToken(run, ev) {
  const rec = run.records[ev.i], ctrl = run.ctrl[ev.i];
  const s = addText(rec.text, rec.phase === "prompt" ? "prompt" : "gen");
  if (rec.phase === "gen") {
    s.classList.add(`th${bin(ctrl.entropy)}`);
    if (ev.played.accent) s.classList.add("accent");
    if ((ctrl.reach ?? 0) > (run.cfg.ambient?.recall?.threshold ?? 0.8)) s.classList.add("recall");
    s.title = `sure ${(100 * (1 - ctrl.entropy)).toFixed(0)}%, p ${rec.p.toFixed(2)}`
      + `, top: ${rec.topk.text.slice(0, 3).map((t) => JSON.stringify(t)).join(" ")}`;
  }
  run.lit?.classList.remove("now");
  run.lit = s;
  s.classList.add("now");
  run.shown.push({ i: ev.i, ctxTime: ev.ctxTime, at: performance.now(), played: ev.played });
  if (rec.phase === "gen" && state.score.style === run.style) {
    state.score.cols.push({ text: rec.text, ctrl, played: ev.played });
    if (state.score.cols.length > 64) state.score.cols.splice(0, 32);
    drawScore($("score"), state.score.cols, run.style, run.cfg, { now: true });
  }
  const box = $("out");
  if (box.scrollHeight - box.scrollTop - box.clientHeight < 80) box.scrollTop = box.scrollHeight;
}

// -------------------------------------------------------------- the trace
// As `sonify live` saves it (out/live/), so `sonify render x.jsonl --timing
// played` re-renders what was heard.
function traceOf(run) {
  if (!run.header) return null;
  const end = { ...(run.end ?? { type: "end", stop_reason: "stopped" }) };
  end.n_gen ??= run.records.filter((r) => r.phase === "gen").length;
  end.text ??= run.records.filter((r) => r.phase === "gen").map((r) => r.text).join("");
  if (run.halted) end.stop_reason = "stopped";
  end.play = { release: run.release, pace: "clock", tokens_per_sec: playbackRate(run.cfg), device: "browser",
               style: run.style };
  return { header: run.header, records: run.records, end };
}

function downloadTrace() {
  const t = traceOf(state.last);
  if (!t) return;
  const lines = [t.header, ...t.records, t.end].map((x) => JSON.stringify(x)).join("\n") + "\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines], { type: "application/jsonl" }));
  const slug = t.header.prompt.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 40) || "prompt";
  a.download = `${slug}.${state.last.style}.jsonl`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// -------------------------------------------------------------- pictures
// The score (the example until the first Play), the patch and the clocks for
// the chosen style.
function drawPictures() {
  if (!state.bundle) return;
  const style = currentStyle();
  const sc = state.score, shown = sc.style ?? style;
  drawScore($("score"), sc.style ? sc.cols : EXAMPLE[style], shown, sc.cfg ?? state.bundle.styles[shown],
    { now: Boolean(state.run && sc.cols.length) });
  $("score-note").textContent = sc.style ? ""
    : "Until you play: the first 16 tokens after “The capital of France is”.";
  $("patch-style").textContent = style;
  renderPatch($("patch"), style);
  drawClock($("clock"), cfgFor(style), Number($("length").value));
  drawTune();
}

// The settings for the chosen style (drawn again only when it changes).
function drawTune() {
  const style = currentStyle();
  if (state.tuneStyle !== style) {
    state.tuneStyle = style;
    $("tune-style").textContent = style;
    renderTune($("tune"), style, state.bundle.styles[style], state.edits[style], tuneChanged);
  }
  tuneChanged();
}

function tuneChanged() {
  const style = currentStyle(), n = Object.keys(state.edits[style]).length;
  const all = Object.values(state.edits).reduce((k, e) => k + Object.keys(e).length, 0);
  $("tune-reset-all").disabled = all === 0;
  $("tune-note").textContent = n === 0 ? "" : `${n} changed, heard from the next Play.`;
}

// ------------------------------------------------------------------ MIDI
function initMidi() {
  if (!MidiOut.supported) return; // Safari: no Web MIDI
  $("midirow").hidden = false;
  const fill = () => {
    const sel = $("midi-out"), keep = sel.value, ports = state.midi.ports();
    sel.replaceChildren(new Option(ports.length ? "MIDI off" : "No MIDI outputs", ""),
      ...ports.map((p) => new Option(p.name, p.id)));
    sel.value = ports.some((p) => p.id === keep) ? keep : "";
    if (sel.value !== keep) useMidi("");
  };
  $("midi-connect").onclick = async () => {
    try {
      await state.midi.connect();
    } catch (e) {
      $("midi-note").textContent = `MIDI isn't available here (${e.message || e}).`;
      return;
    }
    state.midi.access.onstatechange = fill;
    fill();
    $("midi-connect").hidden = true;
    for (const id of ["midi-label", "midi-out", "midi-split", "builtin-label"]) $(id).hidden = false;
    $("midi-note").textContent = state.midi.ports().length ? ""
      : "No MIDI outputs found. On a Mac, turn on the IAC Driver in Audio MIDI Setup to reach a DAW.";
  };
  $("midi-out").onchange = () => useMidi($("midi-out").value);
  $("midi-split").onchange = () => {
    state.midi.panic();
    state.midi.split = $("midi-split").value === "split";
    useMidi($("midi-out").value);
  };
  $("builtin").onchange = () => {
    state.builtin = $("builtin").checked;
    state.out?.gain.setTargetAtTime(state.builtin ? 1 : 0, state.ctx.currentTime, 0.03);
  };
  addEventListener("pagehide", () => state.midi.panic());
}

function useMidi(id) {
  state.midi.use(id);
}

// -------------------------------------------------------------------- UI
function setRunning(on) {
  $("play").disabled = on || !state.ready;
  $("stop").disabled = !on;
  $("prompt").readOnly = on;
  for (const el of document.querySelectorAll("input[name=style], #length")) el.disabled = on;
}

function pickExample(ex) {
  $("hint").textContent = ex.hint;
  if (state.run) return;
  $("prompt").value = ex.prompt;
  if (state.ready) play().catch((e) => onError(String(e)));
}

$("load").onclick = () => load().catch(() => {});
$("play").onclick = () => play().catch((e) => onError(String(e)));
$("stop").onclick = () => stop();
$("forget").onclick = (e) => { e.preventDefault(); forget(); };
$("trace").onclick = (e) => { e.preventDefault(); downloadTrace(); };
$("prompt").addEventListener("input", () => { $("hint").textContent = ""; });
for (const el of document.querySelectorAll("input[name=style], #length")) el.addEventListener("change", drawPictures);
$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    if (!state.run && state.ready) play().catch((err) => onError(String(err)));
  }
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") stop(); });
const frame = () => { pump(); requestAnimationFrame(frame); };
requestAnimationFrame(frame);
setInterval(pump, 250);

window.site = { load, play, stop, state };
init().catch((e) => onError(String(e)));
