// The engine plus a schedule (synth.Player), and the offline render
// (synth.render_trace). The same Player runs offline, in Node for the
// checks, and inside the AudioWorklet (processor.js).
import { ReadoutEngine } from "./readout.js";
import { AmbientEngine } from "./ambient.js";
import { ControlTrack, Normalizer, playbackRate, smoothingFor, tokenOnsets } from "./features.js";
import { trunc } from "./dsp.js";

// opts: {noise} (readout: a noise source; the checks pass numpy's stream).
export function makeEngine(cfg, nBands, bundle, opts = {}) {
  const style = cfg.style ?? "readout";
  const limiterZi = bundle.limiter_zi?.[style] ?? null;
  const kind = cfg.synth.engine ?? "readout";
  if (kind === "readout") return new ReadoutEngine(cfg, nBands, bundle, { ...opts, limiterZi });
  if (kind === "ambient") return new AmbientEngine(cfg, nBands, bundle, { limiterZi });
  throw new Error(`[synth].engine must be readout or ambient, not ${kind}`);
}

export class Player {
  constructor(cfg, nBands, controls, bundle, opts = {}) {
    this.cfg = cfg;
    this.eng = makeEngine(cfg, nBands, bundle, opts);
    this.sr = this.eng.sr;
    this.N = this.eng.block;
    this.n = 0; // blocks rendered
    this.events = []; // [time, kind, payload], in time order
    this.head = 0;
    this.y0 = cfg.smoothing.start_value ?? 0.0;
    this.tracks = new Map();
    for (const k of controls) if (k !== "accent") this.tracks.set(k, new ControlTrack(...smoothingFor(k, cfg), this.y0));
    this.onEvent = null;
  }

  get t() {
    return this.n * this.N / this.sr;
  }

  token(at, rec, ctrl) {
    for (const [name, v] of Object.entries(ctrl)) if (name !== "accent") this.tracks.get(name).push(at, v);
    const isPrompt = rec.phase === "prompt";
    const gain = isPrompt ? this.cfg.playback.prompt_gain : 1.0;
    this.events.push([at, "token", [rec, ctrl, isPrompt, gain]]);
  }

  release(at, final = true) {
    this.events.push([at, "release", final]);
  }

  resume(at) {
    this.events.push([at, "resume", null]);
  }

  // Drop everything scheduled at or after `at` (live mode: stop).
  stop(at) {
    while (this.events.length > this.head && this.events[this.events.length - 1][0] >= at) this.events.pop();
    for (const tr of this.tracks.values()) tr.clear(at);
  }

  // One block: [left, right], N samples each.
  block() {
    const t0 = this.n * this.N / this.sr, t1 = (this.n + 1) * this.N / this.sr;
    while (this.head < this.events.length) {
      const [at, kind, p] = this.events[this.head];
      if (kind === "release" ? at > t0 : at >= t1) break;
      this.head++;
      if (kind === "token") {
        const played = this.eng.token(...p);
        this.onEvent?.("token", [p[0], p[1], played]);
      } else if (kind === "release") {
        this.eng.release(p);
        this.onEvent?.("release", p);
      } else {
        this.eng.resume();
      }
    }
    if (this.head > 1024) {
      this.events = this.events.slice(this.head);
      this.head = 0;
    }
    const ctrl = {};
    const c0 = new Map();
    for (const [k, tr] of this.tracks) c0.set(k, tr.value(t0));
    for (const [k, tr] of this.tracks) ctrl[k] = [c0.get(k), tr.value(t1)];
    this.n += 1;
    return this.eng.process(this.N, ctrl);
  }
}

// synth.render_trace: a whole trace, offline. Returns {left, right, played, sr}.
export function renderTrace(trace, cfg, bundle, { mode = "clock", noise = null } = {}) {
  const h = trace.header, recs = trace.records;
  const bands = bundle.bands;
  const norm = new Normalizer(bundle.calibration, cfg, h.n_layers, bands);
  const ctrls = recs.map((r) => norm.controls(r));
  const onsets = tokenOnsets(recs, cfg, mode);
  const pl = new Player(cfg, bands.length, Object.keys(ctrls[0]), bundle, noise ? { noise } : {});
  const where = new Map(recs.map((r, j) => [r, j]));
  const played = [];
  pl.onEvent = (kind, p) => { if (kind === "token") played.push([where.get(p[0]), p[2]]); };
  const order = recs.map((_, i) => i).filter((i) => Number.isFinite(onsets[i]));
  order.sort((a, b) => onsets[a] - onsets[b] || a - b);
  for (const i of order) pl.token(onsets[i], recs[i], ctrls[i]);
  let endNotes = Math.max(...order.map((i) => onsets[i])) + 1.0 / playbackRate(cfg);
  if (mode === "played") endNotes = trace.end?.play?.release ?? endNotes;
  pl.release(endNotes, true);
  const { sr, N } = pl;
  const nBlocks = Math.ceil((endNotes + cfg.playback.tail_s) * sr / N);
  const left = new Float64Array(nBlocks * N), right = new Float64Array(nBlocks * N);
  for (let k = 0; k < nBlocks; k++) {
    const [l, r] = pl.block();
    left.set(l, k * N);
    right.set(r, k * N);
  }
  const fade = Math.min(left.length, trunc(0.05 * sr));
  const step = (0.0 - 1.0) / (fade - 1);
  for (let i = 0; i < fade; i++) {
    const g = i === fade - 1 ? 0.0 : i * step + 1.0;
    left[left.length - fade + i] *= g;
    right[right.length - fade + i] *= g;
  }
  return { left, right, played, sr, onsets, controls: ctrls, limiter: { minGain: pl.eng.limiter.minGain, clipped: pl.eng.limiter.clipped } };
}
