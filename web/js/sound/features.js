// Records -> controls in [0, 1] -> smoothed control tracks: a port of
// sonify/features.py (pre_signals, Normalizer, token_onsets, ControlTrack).
// The calibration arrives precomputed in web/model/sound.json (sonify/web.py):
// per-layer medians and IQRs, the reach trend, and each pre-signal's sorted
// calibration values for the CDF.
import { pairwiseSum } from "./dsp.js";
import { restTokens } from "./phrasing.js";

const roundHalfEven = (x) => {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
};

const mean = (a, start, n) => pairwiseSum(a, start, n) / n;

// Per-token values before the CDF (features.pre_signals, one record).
export function preSignals(rec, cal, cfg, nLayers, bands) {
  const fc = cfg.features;
  const out = { entropy: rec.entropy, surprisal: rec.surprisal, drift: rec[fc.drift_source] };
  const z = rec.layer_delta.map((v, l) => (v - cal.layer_delta.med[l]) / cal.layer_delta.iqr[l]);
  bands.forEach(([a, b], i) => { out[`band${i}`] = mean(z, a, b - a); });
  if (rec.attn_reach) {
    const src = fc.reach_source, tr = cal.reach;
    if (tr.source !== src) throw new Error(`calibration reach trend is for ${tr.source}, not ${src}`);
    const lp = Math.log1p(rec.pos);
    const zr = rec[src].map((v, l) => (Math.log1p(v) - (tr.a[l] + tr.b[l] * lp)) / tr.s[l]);
    bands.forEach(([a, b], i) => { out[`reach${i}`] = mean(zr, a, b - a); });
    const [lo, hi] = fc.reach_depth;
    const l0 = roundHalfEven(lo * nLayers), l1 = roundHalfEven(hi * nLayers);
    out.reach = mean(zr, l0, l1 - l0);
    out.reach_abs = Math.log1p(mean(rec[src], l0, l1 - l0));
    out.far = mean(rec.attn_far, 0, rec.attn_far.length);
    const ze = rec.attn_entropy.map((v, l) => (v - cal.attn_entropy.med[l]) / cal.attn_entropy.iqr[l]);
    bands.forEach(([a, b], i) => { out[`attn_ent${i}`] = mean(ze, a, b - a); });
  }
  return out;
}

function bisect(r, x, right) {
  let lo = 0, hi = r.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (right ? r[mid] <= x : r[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Pre-signals -> [0, 1] through their calibration CDFs (features.Normalizer).
export class Normalizer {
  constructor(cal, cfg, nLayers, bands) {
    this.cal = cal;
    this.cfg = cfg;
    this.nLayers = nLayers;
    this.bands = bands;
  }

  cdf(name, x) {
    const r = this.cal.ref[name];
    if (x <= r[0]) return 0.0;
    if (x >= r[r.length - 1]) return 1.0;
    return (bisect(r, x, false) + bisect(r, x, true)) / (2.0 * r.length);
  }

  controls(rec) {
    const pre = preSignals(rec, this.cal, this.cfg, this.nLayers, this.bands);
    const out = {};
    for (const [k, v] of Object.entries(pre)) out[k] = this.cdf(k, v);
    const thr = this.cfg.features.accent_threshold;
    out.accent = Math.min(1.0, Math.max(0.0, (out.surprisal - thr) / (1.0 - thr)));
    return out;
  }
}

// ---------------------------------------------------------------- the clock
export function playbackRate(cfg) {
  const pc = cfg.playback;
  return pc.bpm ? pc.bpm / 60.0 * pc.tokens_per_beat : pc.tokens_per_sec;
}

export function tokenOnsets(records, cfg, mode = "clock") {
  const pc = cfg.playback;
  if (mode === "real") return records.map((r) => r.t);
  if (mode === "played") return records.map((r) => r.t_play ?? NaN);
  if (mode !== "clock") throw new Error(`timing must be clock, real or played, not ${mode}`);
  const nPrompt = records.filter((r) => r.phase === "prompt").length;
  const t = new Array(records.length).fill(NaN);
  let start = 0.0;
  if (pc.prompt === "sweep" && nPrompt) {
    for (let i = 0; i < nPrompt; i++) t[i] = i * pc.sweep_s / nPrompt;
    start = pc.sweep_s + pc.sweep_gap_s;
  } else if (pc.prompt !== "skip") {
    throw new Error(`[playback].prompt must be sweep or skip, not ${pc.prompt}`);
  }
  const gen = records.slice(nPrompt), rate = playbackRate(cfg);
  let step = 0.0;
  gen.forEach((r, j) => {
    t[nPrompt + j] = start + step / rate;
    step = j === 0 ? 1.0 + restTokens(r.text, pc) : step + (1.0 + restTokens(r.text, pc));
  });
  return t;
}

export function smoothingFor(name, cfg) {
  const sc = cfg.smoothing;
  const fam = name.replace(/[0-9]+$/, "");
  const d = sc[name] || sc[fam] || sc.default;
  return [d.attack_ms / 1000.0, d.release_ms / 1000.0];
}

// A step function through an asymmetric one-pole, evaluated in closed form
// (features.ControlTrack). push() in time order, read at non-decreasing t.
export class ControlTrack {
  constructor(attack, release, y0 = 0.0) {
    this.attack = Math.max(attack, 1e-4);
    this.release = Math.max(release, 1e-4);
    this.pending = [];
    this.head = 0;
    this.t = null;
    this.v = 0.0;
    this.y = this.y0 = y0;
  }

  push(t, v) {
    this.pending.push([t, v]);
  }

  clear(after = -Infinity) {
    while (this.pending.length > this.head && this.pending[this.pending.length - 1][0] >= after) this.pending.pop();
  }

  seg(y0, v, dt) {
    const tau = v > y0 ? this.attack : this.release;
    return v + (y0 - v) * Math.exp(-dt / tau);
  }

  value(t) {
    while (this.head < this.pending.length && this.pending[this.head][0] <= t) {
      const [tk, vk] = this.pending[this.head++];
      if (this.t !== null) this.y = this.seg(this.y, this.v, tk - this.t);
      this.t = tk;
      this.v = vk;
    }
    if (this.head > 256) {
      this.pending = this.pending.slice(this.head);
      this.head = 0;
    }
    if (this.t === null) return this.y0;
    return this.seg(this.y, this.v, t - this.t);
  }
}
