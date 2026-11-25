// Module worker: loads the tokenizer and the exported graph
// (sonify/onnx_model.py) in onnxruntime-web, and runs prompts token by
// token, posting one record per token (see capture.js).
//
// Messages in:  {type: "load", ep: "webgpu" | "wasm", base: "model/"}
//               {type: "run", prompt, maxNew, includePrompt, force}   force: token ids to generate instead of choosing
//               {type: "stop"}                                       end the current run after this token
//               {type: "tokenize", texts}                            -> {type: "tokens", ids, decoded} (checks)
// Messages out: {type: "progress", loaded, total}, {type: "ready", ...},
//               {type: "header", header}, {type: "record", rec}, {type: "end", end}, {type: "error", message}
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { Tokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/dist/tokenizers.min.mjs";
import { Recorder, argmax } from "./capture.js";

const ORT_VERSION = "1.31.1";
let man = null, tok = null, session = null, ep = null, recorder = null;
let stopRequested = false;

const post = (m) => self.postMessage(m);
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

async function fetchBytes(url, total) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const n = Number(r.headers.get("content-length")) || total;
  const buf = new Uint8Array(n);
  const reader = r.body.getReader();
  let loaded = 0, lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, loaded);
    loaded += value.length;
    if (loaded - lastPost > 8e6) {
      post({ type: "progress", loaded, total: n });
      lastPost = loaded;
    }
  }
  post({ type: "progress", loaded, total: n });
  return buf;
}

async function load({ ep: wanted, base = "model/" }) {
  const t0 = performance.now();
  man = await fetchJson(base + "manifest.json");
  const [tj, tc] = await Promise.all([fetchJson(base + man.tokenizer), fetchJson(base + man.tokenizer_config)]);
  tok = new Tokenizer(tj, tc);
  recorder = new Recorder(man, decode);
  const tTok = performance.now();
  const bytes = await fetchBytes(base + man.model_file, man.model_bytes);
  const tFetch = performance.now();
  ort.env.logLevel = "warning";
  const opts = { executionProviders: [wanted], graphOptimizationLevel: "all" };
  if (wanted === "webgpu") {
    // Keep the KV cache on the GPU between steps; read only the features back.
    opts.preferredOutputLocation = Object.fromEntries(
      man.outputs.filter((n) => n.startsWith("present_")).map((n) => [n, "gpu-buffer"]));
  }
  session = await ort.InferenceSession.create(bytes, opts);
  ep = wanted;
  const tSession = performance.now();
  post({
    type: "ready", ep, ort: ORT_VERSION, crossOriginIsolated: self.crossOriginIsolated,
    threads: ort.env.wasm.numThreads, tokenizer_ms: tTok - t0, fetch_ms: tFetch - tTok,
    session_ms: tSession - tFetch, bytes: bytes.length,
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
  post({ type: "header", header });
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
