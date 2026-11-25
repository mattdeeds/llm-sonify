// The bench page: load the model in a worker, run prompts, show the tokens
// (coloured by entropy) and timings. window.bench is the scripted API that
// sonify/web_check.py drives:
//   await bench.load("webgpu")                     -> ready info
//   await bench.run(prompt, {maxNew, force})       -> {header, records, end}
import { SoundOut, loadBundle } from "./sound/client.js";

const $ = (id) => document.getElementById(id);
let worker = null, pending = null, ready = null;
let lastTrace = null, sound = null, bundle = null, lit = null;
const spans = new Map(); // record index -> its span in #out

function startWorker() {
  if (worker) worker.terminate();
  worker = new Worker("js/engine.js", { type: "module" });
  worker.onmessage = (e) => onMessage(e.data);
  worker.onerror = (e) => fail(e.message || String(e));
}

function fail(message) {
  $("status").textContent = "error: " + message.split("\n")[0];
  console.error(message);
  if (pending) { pending.reject(new Error(message)); pending = null; }
}

function onMessage(m) {
  if (m.type === "progress") {
    $("prog").max = m.total;
    $("prog").value = m.loaded;
    $("status").textContent = `downloading ${(m.loaded / 1e6).toFixed(0)} / ${(m.total / 1e6).toFixed(0)} MB`;
  } else if (m.type === "ready") {
    ready = m;
    $("status").textContent = `ready: ${m.ep}, session ${(m.session_ms / 1000).toFixed(1)} s, `
      + `download ${(m.fetch_ms / 1000).toFixed(1)} s${m.crossOriginIsolated ? "" : ", not cross-origin isolated"}`;
    $("run").disabled = false;
    pending?.resolve(m);
    pending = null;
  } else if (m.type === "header") {
    pending.trace = { header: m.header, records: [], end: null };
    $("out").innerHTML = "";
    spans.clear();
    const p = document.createElement("span");
    p.className = "prompt";
    p.textContent = m.header.prompt;
    $("out").append(p);
  } else if (m.type === "record") {
    pending.trace.records.push(m.rec);
    if (m.rec.phase === "gen") {
      const s = document.createElement("span");
      s.textContent = m.rec.text;
      const h = Math.min(1, m.rec.entropy / 4);
      s.style.color = `color-mix(in oklab, var(--sure) ${(1 - h) * 100}%, var(--unsure))`;
      s.title = `H ${m.rec.entropy.toFixed(2)}  p ${m.rec.p.toFixed(2)}`;
      spans.set(m.rec.i, s);
      $("out").append(s);
    }
  } else if (m.type === "end") {
    const t = pending.trace;
    t.end = m.end;
    t.header.prefill_s = m.end.prefill_s;
    const steps = [...m.end.step_ms].sort((a, b) => a - b);
    const med = steps.length ? steps[steps.length >> 1] : NaN;
    const genS = m.end.total_s - m.end.prefill_s;
    $("stats").textContent =
      `${m.end.n_gen} tokens, prefill ${(m.end.prefill_s * 1000).toFixed(0)} ms (${t.header.prompt_ids.length} prompt tokens), `
      + `${(m.end.n_gen / genS).toFixed(1)} tokens/s, median step ${med.toFixed(1)} ms, stop: ${m.end.stop_reason}`;
    $("stop").disabled = true;
    $("run").disabled = false;
    lastTrace = t;
    $("play").disabled = false;
    pending.resolve(t);
    pending = null;
  } else if (m.type === "tokens") {
    pending.resolve(m);
    pending = null;
  } else if (m.type === "error") {
    fail(m.message);
  }
}

function call(msg) {
  return new Promise((resolve, reject) => {
    pending = { resolve, reject };
    worker.postMessage(msg);
  });
}

const bench = {
  async load(ep) {
    startWorker();
    $("ep").value = ep;
    $("run").disabled = true;
    $("status").textContent = "loading ...";
    return call({ type: "load", ep, base: new URL("model/", location.href).href });
  },
  async run(prompt, { maxNew = 32, includePrompt = true, force = null } = {}) {
    $("run").disabled = true;
    $("stop").disabled = false;
    $("prompt").value = prompt;
    return call({ type: "run", prompt, maxNew, includePrompt, force });
  },
  stop() { worker?.postMessage({ type: "stop" }); },
  tokenize(texts) { return call({ type: "tokenize", texts }); },
  get ready() { return ready; },
};
window.bench = bench;

// Sound: the last run, rendered live by the worklet (one AudioContext per style).
async function play() {
  const style = $("style").value;
  bundle = bundle ?? await loadBundle(new URL("model/sound.json", location.href).href);
  if (sound && sound.style !== style) await hush();
  if (!sound) {
    $("status").textContent = `starting the ${style} engine ...`;
    sound = await SoundOut.create(bundle, style, { onPlayed: (m) => {
      lit?.classList.remove("now");
      lit = spans.get(m.i) ?? lit;
      lit?.classList.add("now");
    } });
  }
  await sound.ctx.resume();
  const s = sound.playTrace(lastTrace);
  $("hush").disabled = false;
  $("status").textContent = `playing (${style}, ${s.seconds.toFixed(0)} s)`;
}

async function hush() {
  if (!sound) return;
  const s = sound;
  sound = null;
  await s.close();
  lit?.classList.remove("now");
  $("hush").disabled = true;
}

$("load").onclick = () => bench.load($("ep").value).catch(() => {});
$("play").onclick = () => play().catch((e) => fail(String(e)));
$("hush").onclick = () => hush();
$("run").onclick = () => bench.run($("prompt").value, { maxNew: Number($("maxNew").value) }).catch(() => {});
$("stop").onclick = () => bench.stop();
