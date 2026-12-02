// Module worker: loads the tokenizer and the exported graph
// (sonify/onnx_model.py) in onnxruntime-web, and runs prompts token by
// token, posting one record per token (see capture.js).
//
// Messages in:  {type: "load", ep: "webgpu" | "wasm" | "auto", base: "model/", cache, warm}
//                 auto: WebGPU if the browser has it and the session builds, else WASM.
//                 cache: keep the graph in the Cache API (CACHE_NAME), load it from there next time.
//                 warm: a two-token run after loading (the first WebGPU run compiles its kernels).
//               {type: "run", prompt, maxNew, includePrompt, force}   force: token ids to generate instead of choosing
//               {type: "stop"}                                       end the current run after this token
//               {type: "tokenize", texts}                            -> {type: "tokens", ids, decoded} (checks)
// Messages out: {type: "progress", loaded, total, from: "network" | "cache"}, {type: "status", text},
//               {type: "ready", ...}, {type: "header", header, prefix}, {type: "record", rec},
//               {type: "end", end}, {type: "error", message}
// prefix: the prompt's first two tokens as text (prompt records start at the third).
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { Tokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/dist/tokenizers.min.mjs";
import { Recorder, argmax } from "./capture.js";

const ORT_VERSION = "1.31.1";
const CACHE_NAME = "llm-sonify-model";
let man = null, tok = null, session = null, ep = null, recorder = null;
let stopRequested = false;

let post = (m) => self.postMessage(m);
// tokenizers.js throws on an empty list; decode() of nothing is "".
const decode = (ids) => (ids.length ? tok.decode(ids) : "");

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") await load(m);
    else if (m.type === "run") await run(m);
    else if (m.type === "stop") stopRequested = true;
    else if (m.type === "tokenize") {
      const ids = m.texts.map(encode);
      post({ type: "tokens", ids, decoded: ids.map(decode), pieces: ids.map((x) => x.map((i) => decode([i]))) });
    }
  } catch (err) {
    post({ type: "error", message: String((err && err.stack) || err) });
  }
};

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

// Read a response body into one buffer, posting progress.
async function readBody(body, n, from) {
  let buf = new Uint8Array(n);
  const reader = body.getReader();
  let loaded = 0, lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > buf.length) { // no or wrong content-length: grow
      const bigger = new Uint8Array(Math.max(buf.length * 2, loaded + value.length));
      bigger.set(buf.subarray(0, loaded));
      buf = bigger;
    }
    buf.set(value, loaded);
    loaded += value.length;
    if (loaded - lastPost > 8e6) {
      post({ type: "progress", loaded, total: n, from });
      lastPost = loaded;
    }
  }
  post({ type: "progress", loaded, total: loaded, from });
  return loaded === buf.length ? buf : buf.subarray(0, loaded);
}

// The graph: from the Cache API if it is there, else from the network,
// streamed into the cache at the same time. A failed or partial download
// stores nothing; other entries (an older graph) are deleted once a new one
// is stored. Returns [bytes, "cache" | "network", stored].
async function fetchModel(url, total, useCache) {
  let cache = null;
  if (useCache && self.caches) {
    try { cache = await caches.open(CACHE_NAME); } catch { cache = null; } // e.g. no storage in this profile
  }
  const hit = cache && await cache.match(url);
  if (hit) {
    try {
      return [await readBody(hit.body, total, "cache"), "cache", true];
    } catch (err) {
      console.warn("cached model unreadable, downloading again", err);
      await cache.delete(url);
    }
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const n = Number(r.headers.get("content-length")) || total;
  if (!cache) return [await readBody(r.body, n, "network"), "network", false];
  const [mine, theirs] = r.body.tee();
  const stored = cache.put(url, new Response(theirs, { headers: { "content-type": "application/octet-stream" } }))
    .then(async () => {
      for (const req of await cache.keys()) if (req.url !== new URL(url, location.href).href) await cache.delete(req);
      return true;
    }, (err) => { console.warn("model not cached:", err); return false; });
  const bytes = await readBody(mine, n, "network");
  return [bytes, "network", await stored];
}

async function webgpuAvailable() {
  try {
    return Boolean(navigator.gpu && await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

async function makeSession(bytes, wanted) {
  const opts = { executionProviders: [wanted], graphOptimizationLevel: "all" };
  if (wanted === "webgpu") {
    // Keep the KV cache on the GPU between steps; read only the features back.
    opts.preferredOutputLocation = Object.fromEntries(
      man.outputs.filter((n) => n.startsWith("present_")).map((n) => [n, "gpu-buffer"]));
  }
  return ort.InferenceSession.create(bytes, opts);
}

// The graph's URL: the manifest's model_url (absolute, or relative to the
// manifest) when it has one, else model_file next to the manifest.
const modelUrl = (base) => new URL(man.model_url ?? man.model_file, base).href;

async function load({ ep: wanted, base = "model/", cache = false, warm = false }) {
  const t0 = performance.now();
  man = await fetchJson(base + "manifest.json");
  const [tj, tc] = await Promise.all([fetchJson(base + man.tokenizer), fetchJson(base + man.tokenizer_config)]);
  tok = new Tokenizer(tj, tc);
  recorder = new Recorder(man, decode);
  const tTok = performance.now();
  let [bytes, from, stored] = await fetchModel(modelUrl(base), man.model_bytes, cache);
  const tFetch = performance.now();
  ort.env.logLevel = "warning";
  const tries = wanted !== "auto" ? [wanted] : (await webgpuAvailable()) ? ["webgpu", "wasm"] : ["wasm"];
  let fallback = null;
  for (const e of tries) {
    post({ type: "status", text: `starting the model (${e === "webgpu" ? "WebGPU" : "WASM, on the CPU"})` });
    try {
      session = await makeSession(bytes, e);
      ep = e;
      break;
    } catch (err) {
      if (e === tries.at(-1)) throw err;
      fallback = String(err?.message ?? err).split("\n")[0];
      console.warn(`${e} session failed, trying the next backend:`, err);
    }
  }
  const nBytes = bytes.length;
  bytes = null; // the session has its own copy
  const tSession = performance.now();
  if (warm) {
    post({ type: "status", text: "warming up" });
    const real = post;
    post = () => {};
    try { await run({ prompt: "Hello", maxNew: 2, includePrompt: false }); } finally { post = real; }
  }
  post({
    type: "ready", ep, ort: ORT_VERSION, crossOriginIsolated: self.crossOriginIsolated,
    threads: ort.env.wasm.numThreads, tokenizer_ms: tTok - t0, fetch_ms: tFetch - tTok,
    session_ms: tSession - tFetch, warm_ms: performance.now() - tSession, bytes: nBytes, from, stored, fallback,
  });
}

function emptyPast() {
  const dims = [man.n_kv_heads, 0, man.head_dim];
  return man.inputs.slice(1).map(() => new ort.Tensor("float32", new Float32Array(0), dims));
}

// One forward step: ids on top of the cache. Returns the features (typed
// arrays, f.Q = ids.length) and the new cache; disposes the old one.
async function step(ids, past) {
  const feeds = { input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [ids.length]) };
  man.inputs.slice(1).forEach((name, i) => { feeds[name] = past[i]; });
  const out = await session.run(feeds);
  const present = man.outputs.filter((n) => n.startsWith("present_")).map((n) => out[n]);
  for (const t of past) if (t.location === "gpu-buffer") t.dispose();
  const f = { Q: ids.length };
  for (const k of ["logp", ...man.layer_outputs, ...man.vector_outputs]) f[k] = out[k].data;
  return [f, present];
}

function encode(prompt) {
  if (man.prompt_format !== "raw") throw new Error(`prompt_format ${man.prompt_format} isn't supported in the browser yet`);
  return tok.encode(prompt, { add_special_tokens: false }).ids;
}

async function run({ prompt, maxNew, includePrompt = true, force = null }) {
  stopRequested = false;
  const cc = man.capture;
  maxNew = force ? force.length : (maxNew ?? cc.max_new_tokens);
  const ids = encode(prompt);
  const n = ids.length;
  if (n === 0) throw new Error("empty prompt");
  const header = {
    type: "header", model: man.model, n_layers: man.n_layers, n_heads: man.n_heads, vocab_size: man.vocab_size,
    prompt, prompt_format: man.prompt_format, prompt_ids: ids, massive_dims: man.massive_dims, capture: cc,
    device: ep, variant: man.variant, versions: { "onnxruntime-web": ORT_VERSION, "tokenizers.js": "0.2.0" },
    created: new Date().toISOString().slice(0, 19), user_agent: navigator.userAgent,
  };
  post({ type: "header", header, prefix: decode(ids.slice(0, 2)) });
  let i = 0;
  const emit = (rec) => { rec.i = i++; post({ type: "record", rec }); };
  const eos = new Set(man.eos_ids);

  const t0 = performance.now();
  const now = () => (performance.now() - t0) / 1000;
  recorder.reset();
  let [f, past] = await step(ids, emptyPast());
  header.prefill_s = now();
  const ctx = [0];
  for (let pos = 1; pos < n; pos++) ctx.push(recorder.ctxStep(recorder.vec(f, "mid", pos)));
  if (includePrompt) {
    for (let pos = 1; pos < n - 1; pos++) {
      emit(recorder.record(f, pos, pos, ids[pos + 1], "prompt", recorder.prevOf(f, pos - 1), now(), ctx[pos]));
    }
  }
  let qi = n - 1, pos = n - 1;
  let prev = n >= 2 ? recorder.prevOf(f, n - 2) : null;
  let dctx = ctx[n - 1];
  let stop = "max_new_tokens";
  const gen = [], stepMs = [];
  for (let s = 0; s < maxNew; s++) {
    const V = man.vocab_size;
    const tid = force ? force[s] : argmax(f.logp.subarray(qi * V, (qi + 1) * V));
    emit(recorder.record(f, qi, pos, tid, "gen", prev, now(), dctx));
    gen.push(tid);
    if (cc.stop_at_eos && eos.has(tid)) { stop = "eos"; break; }
    if (s === maxNew - 1) break;
    if (stopRequested) { stop = "stopped"; break; }
    prev = recorder.prevOf(f, qi);
    const ts = performance.now();
    [f, past] = await step([tid], past);
    stepMs.push(performance.now() - ts);
    qi = 0;
    pos += 1;
    dctx = recorder.ctxStep(recorder.vec(f, "mid", 0));
  }
  for (const t of past) if (t.location === "gpu-buffer") t.dispose();
  const total = now();
  post({
    type: "end",
    end: {
      type: "end", stop_reason: stop, n_gen: gen.length, total_s: total, prefill_s: header.prefill_s,
      text: decode(gen), step_ms: stepMs,
    },
  });
}
