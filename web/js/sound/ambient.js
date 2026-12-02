// The ambient engine: a port of sonify/ambient.py (Key, Harmony, Mallets,
// Pad, AmbientEngine). See that file's docstring for what each part does.
import { pause, weight } from "./phrasing.js";
import { playbackRate } from "./features.js";
import {
  FDNReverb, Limiter, OneShots, PingPong, TWO_PI, clip, db, linspace, midiHz, mix32, mod, panGains, pairwiseSum,
  powN, trunc, zeros2,
} from "./dsp.js";

export const MODES = {
  ionian: [0, 2, 4, 5, 7, 9, 11],
  dorian: [0, 2, 3, 5, 7, 9, 10],
  phrygian: [0, 1, 3, 5, 7, 8, 10],
  lydian: [0, 2, 4, 6, 7, 9, 11],
  mixolydian: [0, 2, 4, 5, 7, 9, 10],
  aeolian: [0, 2, 3, 5, 7, 8, 10],
};
const NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

// Python's round() (half to even), for the layer ranges.
const roundHalfEven = (x) => {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
};

export class Key {
  constructor(tonic, mode) {
    if (!(mode in MODES)) throw new Error(`[ambient.key].mode must be one of ${Object.keys(MODES)}, not ${mode}`);
    this.tonic = tonic;
    this.mode = mode;
    this.steps = MODES[mode];
  }

  note(degree) {
    return this.tonic + 12 * Math.floor(degree / 7) + this.steps[mod(degree, 7)];
  }

  pitchClass(degree) {
    return mod(this.note(degree), 12);
  }
}

export const tokenDegree = (tokenId) => mix32((tokenId ^ 0x2c1b3c6d) >>> 0) % 7;

// The note of pitch class pc in [lo, hi] nearest prev, pulled toward center.
export function voiceLead(pc, prev, lo, hi, center, pull) {
  let best = null, bestKey = Infinity;
  for (let n = lo; n <= hi; n++) {
    if (mod(n, 12) !== pc) continue;
    const key = Math.abs(n - prev) + pull * Math.abs(n - center);
    if (key < bestKey) { best = n; bestKey = key; }
  }
  if (best === null) throw new Error(`range ${lo}-${hi} holds no pitch class ${pc}`);
  return best;
}

// itertools.permutations order.
function* permutations(items) {
  if (items.length <= 1) { yield [...items]; return; }
  for (let i = 0; i < items.length; i++) {
    const rest = [...items.slice(0, i), ...items.slice(i + 1)];
    for (const p of permutations(rest)) yield [items[i], ...p];
  }
}

// ------------------------------------------------------------------ harmony
export class Harmony {
  constructor(h, k, sr) {
    this.h = h;
    this.home = k.tonic;
    this.mode = k.mode;
    this.prog = h.progression.map(Number);
    this.minHold = h.min_hold_s * sr;
    this.minKeyHold = h.min_key_hold_s * sr;
    this.minCadence = h.cadence_min_s * sr;
    this.reset(-Infinity);
  }

  reset(now) {
    this.key = new Key(this.home, this.mode);
    this.step = 0;
    this.acc = 0.0;
    this.after = null;
    this.since = this.keySince = now;
    this.keyTurn = 0;
  }

  get root() {
    return this.prog[mod(this.step, this.prog.length)];
  }

  chordDegrees() {
    const r = this.root;
    return [mod(r, 7), mod(r + 2, 7), mod(r + 4, 7)];
  }

  chordPcs() {
    return this.chordDegrees().map((d) => this.key.pitchClass(d));
  }

  name() {
    const [r, t, f] = this.chordPcs();
    const third = mod(t - r, 12), fifth = mod(f - r, 12);
    return NAMES[r] + (fifth === 6 ? "dim" : third === 3 ? "m" : "");
  }

  update(drift, now, move = true) {
    const h = this.h;
    if (drift >= h.key_drift && now - this.keySince >= this.minKeyHold) {
      const steps = h.key_steps;
      let t = this.key.tonic + steps[mod(this.keyTurn, steps.length)];
      while (t > this.home + 5) t -= 12;
      while (t < this.home - 6) t += 12;
      this.key = new Key(t, this.mode);
      this.keyTurn += 1;
      this.step = 0;
      this.acc = 0.0;
      this.after = null;
      this.since = this.keySince = now;
      return "key";
    }
    this.acc += Math.max(0.0, drift - h.drift_floor);
    if (move && this.acc >= h.change_at && now - this.since >= this.minHold) {
      const was = this.root;
      this.step = this.after === null ? this.step + 1 : this.after;
      this.after = null;
      while (this.root === was && new Set(this.prog).size > 1) this.step += 1;
      this.acc = 0.0;
      this.since = now;
      return "chord";
    }
    return null;
  }

  cadence(now) {
    if (this.root === this.prog[0] || now - this.since < this.minCadence) return null;
    this.after = this.step + 1;
    this.step = 0;
    this.since = now;
    return "cadence";
  }

  snap(degree, h) {
    const d = mod(degree, 7);
    let best = d, bestDist = 99;
    for (const c of this.chordDegrees()) {
      for (const cand of [c - 7, c, c + 7]) {
        const dist = Math.abs(cand - d);
        if (dist < bestDist || (dist === bestDist && (cand > d) === Boolean(h & 1))) {
          best = cand;
          bestDist = dist;
        }
      }
    }
    return best;
  }
}

// ------------------------------------------------------------------- voices
export class Mallets {
  constructor(m, sr) {
    this.sr = sr;
    this.m = m;
    const V = m.max_voices;
    this.V = V;
    this.freq = new Float64Array(V);
    this.amp = new Float64Array(V);
    this.pan = new Float64Array(V);
    this.age = new Float64Array(V);
    this.rel = new Float64Array(V).fill(-1.0);
    this.att = new Float64Array(V).fill(1.0);
    this.index = new Float64Array(V);
    this.reltauV = new Float64Array(V).fill(1.0);
    this.group = new Int32Array(V);
    this.on = new Uint8Array(V);
    this.phase = new Float64Array(V);
    this.decay = m.decay_s * sr;
    this.idxTau = m.bright_decay_s * sr;
    this.tineTau = m.tine_decay_ms * sr / 1000;
    this.reltau = m.release_ms * sr / 1000;
    this.endAge = this.decay * Math.log(Math.pow(10, 70 / 20));
  }

  add(f, a, pan, attackS, index, holdS = null, releaseS = null, delayS = 0.0, group = 0) {
    let i = this.on.indexOf(0);
    if (i < 0) {
      i = 0;
      for (let v = 1; v < this.V; v++) if (this.age[v] > this.age[i]) i = v;
    }
    this.freq[i] = f; this.amp[i] = a; this.pan[i] = pan;
    this.age[i] = -delayS * this.sr;
    this.att[i] = Math.max(attackS * this.sr, 1.0);
    this.index[i] = index;
    this.phase[i] = 0.0;
    this.rel[i] = holdS === null ? -1.0 : holdS * this.sr;
    this.reltauV[i] = releaseS === null ? this.reltau : Math.max(releaseS * this.sr, 1.0);
    this.group[i] = group;
    this.on[i] = 1;
  }

  release(groups = null) {
    for (let v = 0; v < this.V; v++) {
      if (!this.on[v] || (groups !== null && !groups.includes(this.group[v]))) continue;
      if (this.rel[v] < 0 || this.rel[v] > this.age[v]) this.rel[v] = Math.max(this.age[v], 0.0);
    }
  }

  process(n) {
    const out = zeros2(n);
    const sr = this.sr, tg = this.m.tine_gain;
    for (let v = 0; v < this.V; v++) {
      if (!this.on[v]) continue;
      const inc = this.freq[v] / sr, p0 = this.phase[v], rel = this.rel[v];
      const [gl, gr] = panGains(this.pan[v]);
      let c = 0.0;
      for (let i = 0; i < n; i++) {
        c = i === 0 ? inc : c + inc;
        const age0 = this.age[v] + i, age = Math.max(age0, 0.0);
        let env = (age0 >= 0 ? 1 : 0) * (1.0 - Math.exp(-age / this.att[v])) * Math.exp(-age / this.decay);
        if (rel >= 0) env = env * Math.exp(-Math.max(age - rel, 0.0) / this.reltauV[v]);
        const I = this.index[v] * (0.25 + 0.75 * Math.exp(-age / this.idxTau));
        const ph = TWO_PI * (p0 + c);
        let s = Math.sin(ph + I * Math.sin(ph));
        if (tg) s = s + tg * Math.exp(-age / this.tineTau) * Math.sin(4 * ph);
        const y = this.amp[v] * env * s;
        out[0][i] += gl * y;
        out[1][i] += gr * y;
        if (i === n - 1) this.phase[v] = (p0 + c) % 1.0;
      }
      this.age[v] += n;
      if (this.age[v] > this.endAge || (rel >= 0 && this.age[v] - rel > 8.0 * this.reltauV[v])) this.on[v] = 0;
    }
    return out;
  }
}

export class Pad {
  static SLOTS = 3;

  constructor(p, notes, sr) {
    this.p = p;
    this.sr = sr;
    const B = notes.length, S = Pad.SLOTS;
    this.B = B;
    this.note = notes.map(Number);
    this.f = Array.from({ length: B }, () => new Float64Array(S));
    this.g = Array.from({ length: B }, () => new Float64Array(S));
    this.tgt = Array.from({ length: B }, () => new Float64Array(S));
    this.phase = Array.from({ length: B }, () => Array.from({ length: S }, () => new Float64Array(2)));
    for (let b = 0; b < B; b++) {
      this.f[b][0] = midiHz(this.note[b]);
      this.g[b][0] = this.tgt[b][0] = 1.0;
    }
    this.rate = 1.0 / (p.xfade_s * sr);
    this.H = p.harmonics;
    this.pan = [...p.pans, ...new Array(B).fill(0.0)].slice(0, B);
    this.r = Math.pow(2.0, p.detune_cents / 2400.0);
  }

  set(b, note) {
    if (note === this.note[b]) return;
    this.note[b] = note;
    this.tgt[b].fill(0.0);
    const f = midiHz(note);
    for (let s = 0; s < Pad.SLOTS; s++) {
      if (this.g[b][s] > 0 && this.f[b][s] === f) { // back to a note still fading out: fade it back in
        this.tgt[b][s] = 1.0;
        return;
      }
    }
    let s = 0;
    for (let k = 1; k < Pad.SLOTS; k++) if (this.g[b][k] < this.g[b][s]) s = k;
    this.f[b][s] = f;
    this.phase[b][s].fill(0.0);
    this.g[b][s] = 0.0;
    this.tgt[b][s] = 1.0;
  }

  process(n, act0, act1) {
    const p = this.p, sr = this.sr, H = this.H;
    const out = zeros2(n);
    const w = new Float64Array(H), w2 = new Float64Array(H);
    const ph = new Float64Array(n), sig = new Float64Array(n), lvl = new Float64Array(n), ramp = new Float64Array(n);
    for (let b = 0; b < this.B; b++) {
      const a = linspace(act0[b], act1[b], n);
      for (let i = 0; i < n; i++) lvl[i] = db(p.gain_db) * (p.floor + (1.0 - p.floor) * powN(clip(a[i], 0, 1), p.curve));
      const bright = p.bright_min + (p.bright_max - p.bright_min) * clip(0.5 * (act0[b] + act1[b]), 0, 1);
      for (let h = 0; h < H; h++) w[h] = (1.0 / (h + 1)) / (1.0 + Math.pow((h + 1) / bright, 4));
      for (let h = 0; h < H; h++) w2[h] = w[h] * w[h];
      const wn = Math.sqrt(pairwiseSum(w2));
      for (let h = 0; h < H; h++) w[h] /= wn;
      for (let s = 0; s < Pad.SLOTS; s++) {
        const g0 = this.g[b][s], t = this.tgt[b][s];
        if (g0 === 0.0 && t === 0.0) continue;
        const g1 = t > g0 ? Math.min(g0 + this.rate * n, t) : Math.max(g0 - this.rate * n, t);
        const gs = (g1 - g0) / n;
        for (let i = 0; i < n; i++) ramp[i] = Math.sin(0.5 * Math.PI * (i * gs + g0));
        this.g[b][s] = g1;
        for (let c = 0; c < 2; c++) {
          const ratio = c === 0 ? this.r : 1.0 / this.r, side = c === 0 ? -1.0 : 1.0;
          const inc = this.f[b][s] * ratio / sr, p0 = this.phase[b][s][c];
          let acc = 0.0;
          for (let i = 0; i < n; i++) {
            acc = i === 0 ? inc : acc + inc;
            ph[i] = p0 + acc;
          }
          this.phase[b][s][c] = ph[n - 1] % 1.0;
          for (let i = 0; i < n; i++) {
            let v = 0.0;
            for (let h = 0; h < H; h++) v += w[h] * Math.sin(TWO_PI * (h + 1) * ph[i]);
            sig[i] = v;
          }
          const [gl, gr] = panGains(this.pan[b] + 0.5 * side);
          for (let i = 0; i < n; i++) {
            const y = lvl[i] * ramp[i] * sig[i];
            out[0][i] += gl * y;
            out[1][i] += gr * y;
          }
        }
      }
    }
    return out;
  }
}

// ------------------------------------------------------------------- engine
export class AmbientEngine {
  constructor(cfg, nBands, bundle, { limiterZi = null } = {}) {
    this.cfg = cfg;
    const A = cfg.ambient;
    this.A = A;
    this.sr = cfg.synth.sample_rate;
    this.block = cfg.synth.block;
    this.en = cfg.enable;
    this.nBands = nBands;
    this.samples = 0;
    this.harm = new Harmony(A.harmony, A.key, this.sr);

    const m = A.melody;
    this.mel = new Mallets(m, this.sr);
    [this.lo, this.hi] = m.range;
    this.center = m.center == null ? 0.5 * (this.lo + this.hi) : m.center;
    this.prev = this.center;
    this.lastPromptNote = -Infinity;
    this.promptGap = m.prompt_min_gap_ms * this.sr / 1000;

    this.halo = new Mallets({ ...A.halo, tine_gain: 0.0, tine_decay_ms: 1.0 }, this.sr);
    this.recall = new Mallets(A.recall, this.sr);
    this.history = new Map(); // token position -> [degree, note, pan]
    this.prevText = null;
    this.rate = playbackRate(cfg);

    const p = A.pad;
    const roles = [...p.roles], ranges = p.ranges.map((r) => [...r]);
    while (roles.length < nBands) {
      const j = roles.length - p.roles.length;
      roles.push(roles[j]);
      ranges.push([ranges[j][0] + 12, ranges[j][1] + 12]);
    }
    this.padRoles = roles.slice(0, nBands);
    this.padRanges = ranges.slice(0, nBands);
    this.lowLimit = p.low_limit;
    this.pad = new Pad(p, this.padVoicing(null), this.sr);

    const e = A.echo;
    this.delayS = e.delay_tokens / playbackRate(cfg);
    const dms = this.delayS * 1000.0;
    const echoCfg = {
      delay_min_ms: dms, delay_max_ms: dms, delay_glide_ms: 1.0, damping_hz: e.damping_hz,
      reverb_rt60_s: e.reverb_rt60_s, reverb_damping_hz: e.reverb_damping_hz,
    };
    this.delay = new PingPong(echoCfg, this.sr, this.block);
    this.reverb = new FDNReverb(echoCfg, this.sr, this.block);
    this.limiter = new Limiter(cfg.master, this.sr, limiterZi);
    this.oneshots = new OneShots();
    this.chimeCache = new Map();
    this.ending = false;
    this.fade = 1.0;
    this.fadeTau = cfg.master.end_fade_s * this.sr;
    this.fadeinTau = (p.fade_in_s ?? 0.05) * this.sr;
  }

  // ------------------------------------------------------- harmony
  padVoicing(current) {
    const r = this.harm.root;
    const mids = this.padRanges.map(([lo, hi]) => 0.5 * (lo + hi));
    const prev = current === null ? mids : [...current];
    const place = (b, role) => {
      const [lo, hi] = this.padRanges[b];
      return voiceLead(this.harm.key.pitchClass(r + role), prev[b], lo, hi, mids[b], 0.0);
    };
    const upper = [];
    for (let b = 1; b < Math.min(4, this.padRoles.length); b++) upper.push(b);
    const identity = upper.map((b) => this.padRoles[b]);
    let best = null, bestCost = Infinity;
    for (const perm of permutations(identity)) {
      const notes = upper.map((b, j) => place(b, perm[j]));
      let cost = 0;
      upper.forEach((b, j) => { cost += Math.abs(notes[j] - prev[b]); });
      const bass = place(0, this.padRoles[0]);
      let low = 0;
      for (const n of notes) if (n < this.lowLimit && ![0, 7].includes(mod(n - bass, 12))) low++;
      cost += 24.0 * low;
      const allv = [bass, ...notes];
      let clash = 0;
      for (let i = 0; i < allv.length; i++) {
        for (let j = i + 1; j < allv.length; j++) if ([1, 13].includes(Math.abs(allv[i] - allv[j]))) clash++;
      }
      cost += 24.0 * clash;
      if (current === null) cost = perm.every((x, j) => x === identity[j]) ? 0.0 : Infinity;
      if (cost < bestCost) {
        best = new Map(upper.map((b, j) => [b, notes[j]]));
        bestCost = cost;
      }
    }
    return this.padRoles.map((role, b) => (best.has(b) ? best.get(b) : place(b, role)));
  }

  revoice() {
    this.padVoicing(this.pad.note).forEach((note, b) => this.pad.set(b, note));
  }

  // --------------------------------------------------------- events
  blur(e) {
    return Math.pow(clip(e, 0.0, 1.0), this.A.blur.curve);
  }

  pick(rec, e, h, p) {
    let deg;
    if (p === "stop" && (this.en.phrase ?? true)) {
      deg = 0;
    } else {
      deg = tokenDegree(rec.id);
      if (e < this.A.harmony.snap_below) deg = this.harm.snap(deg, h >>> 8);
    }
    const m = this.A.melody;
    const note = voiceLead(this.harm.key.pitchClass(deg), this.prev, this.lo, this.hi, this.center, m.center_pull);
    return [deg, note];
  }

  harmonyState() {
    return { chord: this.harm.name(), chord_pcs: this.harm.chordPcs(), key: this.harm.key.tonic, pad: [...this.pad.note] };
  }

  token(rec, ctrl, isPrompt = false, gain = 1.0) {
    const played = { notes: [], accent: null, melody: null, change: null, recall: null, level: null, hold: null };
    const m = this.A.melody;
    const h = mix32((rec.id ^ 0x68e31da4) >>> 0);
    const e = ctrl.entropy ?? 0.0;
    const pan = m.pan_spread * ((((h >>> 16) & 0xffff) / 65535.0) * 2.0 - 1.0);
    const pos = (rec.pos ?? -2) + 1;
    const phrase = this.en.phrase ?? true;
    const text = rec.text ?? "";
    let p, w;
    if (isPrompt) { // a long prompt's sweep would be a cluster: thin it out
      p = null;
      w = "word";
      if (this.samples - this.lastPromptNote < this.promptGap) {
        this.history.set(pos, [...this.pick(rec, e, h, null), pan]);
        Object.assign(played, this.harmonyState(), { weight: "none", pause: null });
        return played;
      }
      this.lastPromptNote = this.samples;
    } else {
      p = phrase ? pause(text) : null;
      w = phrase ? weight(text, this.prevText, p) : "word";
      this.prevText = text;
      if (this.en.drift) played.change = this.harm.update(ctrl.drift ?? 0.0, this.samples, p !== "stop");
      if (p === "stop") played.change = this.harm.cadence(this.samples) || played.change;
      if (played.change) this.revoice();
    }
    Object.assign(played, this.harmonyState(), { weight: w, pause: p });

    let note = null;
    if (w !== "none") {
      let deg;
      [deg, note] = this.pick(rec, e, h, p);
      this.prev = note;
      this.history.set(pos, [deg, note, pan]);
      const b = this.en.timbre ? this.blur(e) : 0.0;
      const attack = (m.attack_ms + (m.blur_attack_ms - m.attack_ms) * b) / 1000;
      const index = m.index + (m.blur_index - m.index) * b;
      const jitter = m.velocity_jitter_db * (((h & 0xffff) / 65535.0) * 2.0 - 1.0);
      let level = db(m.gain_db + jitter) * gain;
      if (w === "light") { // short and quiet; the held word note rings on under it
        const ph = this.A.phrase;
        level *= db(ph.light_gain_db);
        if (m.legato) this.mel.release([1]);
        played.hold = ph.light_hold_ms / 1000;
        this.mel.add(midiHz(note), level, pan, attack, index, played.hold, ph.light_release_ms / 1000, 0.0, 1);
      } else {
        if (m.legato) this.mel.release();
        this.mel.add(midiHz(note), level, pan, attack, index);
      }
      played.notes.push([note, level, pan]);
      played.melody = note;
      played.level = level;
    }

    if (!isPrompt) {
      this.halo.release();
      if (this.en.chord) this.haloNotes(rec, played);
      if ((this.en.recall ?? true) && this.en.echo) this.recallNote(rec, ctrl, played, gain);
    }

    const acc = ctrl.accent ?? 0.0;
    const pb = this.cfg.playback;
    if (this.en.accent && acc > 0 && (!isPrompt || pb.prompt_accents)) {
      const c = this.A.chime;
      const cnote = (note === null ? this.prev : note) + 12.0 * c.octave;
      const wave = this.chimeWave(cnote), s = db(c.gain_db) * acc * gain;
      const [gl, gr] = panGains(-pan);
      const L = new Float64Array(wave.length), R = new Float64Array(wave.length);
      for (let i = 0; i < wave.length; i++) {
        const v = wave[i] * s;
        L[i] = gl * v;
        R[i] = gr * v;
      }
      this.oneshots.add(L, R);
      played.accent = [cnote, acc * gain];
    }
    return played;
  }

  recallNote(rec, ctrl, played, gain) {
    const rc = this.A.recall;
    const r = ctrl.reach ?? 0.0, thr = rc.threshold;
    const peaks = rec.attn_peak, reach = rec.attn_reach_max;
    if (r <= thr || !peaks || !peaks.length || !reach || !reach.length) return;
    const L = peaks.length;
    const [lo, hi] = this.cfg.features.reach_depth;
    let best = roundHalfEven(lo * L);
    for (let l = best + 1; l < roundHalfEven(hi * L); l++) if (reach[l] > reach[best]) best = l;
    const k = Number(peaks[best]);
    if (rec.pos - k < rc.min_back || !this.history.has(k)) return;
    const [deg, srcNote, srcPan] = this.history.get(k);
    const [a, b] = rc.range;
    const note = voiceLead(this.harm.key.pitchClass(deg), srcNote + 12 * rc.octave, a, b, 0.5 * (a + b), 0.0);
    const level = db(rc.gain_db) * Math.pow((r - thr) / (1.0 - thr), rc.curve) * gain;
    const delay = rc.offset_tokens / this.rate;
    this.recall.release();
    this.recall.add(midiHz(note), level, -srcPan, rc.attack_ms / 1000, rc.index, null, null, delay);
    played.recall = [note, level, k, delay];
  }

  haloNotes(rec, played) {
    const hl = this.A.halo;
    const ps = rec.topk.p.map((p) => Math.max(p, 1e-9));
    const tot = pairwiseSum(ps);
    const q = ps.map((p) => p / tot);
    const spread = q.length > 1 ? -pairwiseSum(q.map((x) => x * Math.log(x))) / Math.log(q.length) : 0.0;
    const level = db(hl.gain_db) * Math.pow(spread, hl.curve);
    const alts = [];
    rec.topk.ids.forEach((tid, j) => { if (tid !== rec.id) alts.push([tid, rec.topk.p[j]]); });
    if (level < db(-80) || !alts.length) return;
    const w = alts.map(([, p]) => Math.pow(Math.max(p, 1e-9), hl.prob_gamma));
    const wn = Math.sqrt(pairwiseSum(w.map((x) => x * x)));
    for (let i = 0; i < w.length; i++) w[i] /= wn;
    const [lo, hi] = hl.range, attack = hl.attack_ms / 1000;
    alts.forEach(([tid], r) => {
      const hh = mix32((tid ^ 0x1b873593) >>> 0);
      const pc = this.harm.key.pitchClass(this.harm.snap(tokenDegree(tid), hh));
      const cands = [];
      for (let x = lo; x <= hi; x++) if (mod(x, 12) === pc) cands.push(x);
      const note = cands[(hh >>> 4) % cands.length];
      const pan = hl.pan_spread * Math.floor((r + 2) / 2) / 3.0 * (r % 2 ? 1.0 : -1.0);
      this.halo.add(midiHz(note), level * w[r], pan, attack, hl.index);
      played.notes.push([note, level * w[r], pan]);
    });
  }

  release(final = false) {
    this.ending = this.ending || final;
  }

  // Live mode, a new prompt: the state a fresh engine starts in.
  resume() {
    this.ending = false;
    this.harm.reset(-Infinity);
    this.padVoicing(null).forEach((note, b) => this.pad.set(b, note));
    this.history.clear();
    this.prevText = null;
    this.prev = this.center;
    this.lastPromptNote = -Infinity;
  }

  // Every chime wave (an octave over a melody note), now rather than in the audio callback.
  warm() {
    const o = 12 * this.A.chime.octave;
    for (let note = this.lo; note <= this.hi; note++) this.chimeWave(note + o);
  }

  chimeWave(note) {
    if (this.chimeCache.has(note)) return this.chimeCache.get(note);
    const c = this.A.chime, sr = this.sr, f = midiHz(note);
    const dur = 5.0 * Math.max(...c.decays_s);
    const N = trunc(dur * sr);
    const y = new Float64Array(N);
    c.harmonics.forEach((h, j) => {
      if (f * h < 0.45 * sr) {
        const amp = c.amps[j], dec = c.decays_s[j];
        for (let i = 0; i < N; i++) {
          const t = i / sr;
          y[i] += amp * Math.sin(TWO_PI * f * h * t) * Math.exp(-t / dec);
        }
      }
    });
    let peak = 0.0;
    const att = c.attack_ms / 1000;
    for (let i = 0; i < N; i++) {
      y[i] *= Math.min(1.0, (i / sr) / att);
      peak = Math.max(peak, Math.abs(y[i]));
    }
    for (let i = 0; i < N; i++) y[i] /= peak;
    this.chimeCache.set(note, y);
    return y;
  }

  // ---------------------------------------------------------- audio
  process(n, ctrl) {
    const A = this.A;
    const c = (name, dflt = 0.0) => ctrl[name] ?? [dflt, dflt];
    const melody = this.mel.process(n), halo = this.halo.process(n), recall = this.recall.process(n);
    const chime = this.oneshots.process(n);
    let pad;
    if (this.en.drones) {
      const a0 = [], a1 = [];
      for (let b = 0; b < this.nBands; b++) {
        const v = c(`band${b}`, 0.5);
        a0.push(v[0]);
        a1.push(v[1]);
      }
      pad = this.pad.process(n, a0, a1);
    } else {
      pad = zeros2(n);
    }
    // The end fade (and live mode's swell back in), before the pad reaches
    // the reverb: faded after it, the reverb went on being fed and left a
    // faint wash after the final release that never stopped.
    if (this.ending || this.fade < 1.0) {
      const [target, tau] = this.ending ? [0.0, this.fadeTau] : [1.0, this.fadeinTau];
      let f1 = target + (this.fade - target) * Math.exp(-n / tau);
      if (!this.ending && f1 > 0.9999) f1 = 1.0;
      const ramp = linspace(this.fade, f1, n);
      for (let ch = 0; ch < 2; ch++) for (let i = 0; i < n; i++) pad[ch][i] *= ramp[i];
      this.fade = f1;
    }
    const bl = A.blur;
    let b0 = 0.0, b1 = 0.0;
    if (this.en.timbre) [b0, b1] = c("entropy").map((v) => this.blur(v));
    const b = linspace(b0, b1, n);
    const dry = zeros2(n);
    for (let ch = 0; ch < 2; ch++) for (let i = 0; i < n; i++) dry[ch][i] = melody[ch][i] * (1.0 - bl.dry_cut * b[i]);

    const e = A.echo;
    let wet;
    if (this.en.echo) {
      const [r0, r1] = c("reach").map((v) => clip(v, 0, 1));
      const r = linspace(r0, r1, n);
      const fbk = (x) => e.feedback_min + (e.feedback_max - e.feedback_min) * x;
      const src = zeros2(n), sent = zeros2(n);
      for (let i = 0; i < n; i++) {
        const send = e.send_min + (e.send_max - e.send_min) * powN(r[i], e.send_curve);
        for (let ch = 0; ch < 2; ch++) {
          src[ch][i] = melody[ch][i] + chime[ch][i] + e.halo_send * halo[ch][i] + e.recall_send * recall[ch][i];
          sent[ch][i] = src[ch][i] * send;
        }
      }
      const echo = this.delay.process(sent, n, this.delayS, fbk(r0), fbk(r1));
      const vin = zeros2(n);
      for (let i = 0; i < n; i++) {
        const rsend = e.reverb_send + bl.reverb_send * b[i];
        for (let ch = 0; ch < 2; ch++) {
          vin[ch][i] = src[ch][i] * rsend + e.halo_to_reverb * (halo[ch][i] + recall[ch][i])
            + e.echo_to_reverb * echo[ch][i] + e.pad_to_reverb * pad[ch][i];
        }
      }
      const verb = this.reverb.process(vin, n);
      const wg = db(e.wet_gain_db);
      wet = zeros2(n);
      for (let ch = 0; ch < 2; ch++) for (let i = 0; i < n; i++) wet[ch][i] = wg * (echo[ch][i] + verb[ch][i]);
    } else {
      wet = zeros2(n);
    }

    const mg = db(this.cfg.master.gain_db), mix = zeros2(n);
    for (let ch = 0; ch < 2; ch++) {
      for (let i = 0; i < n; i++) {
        mix[ch][i] = (dry[ch][i] + halo[ch][i] + recall[ch][i] + chime[ch][i] + pad[ch][i] + wet[ch][i]) * mg;
      }
    }
    const out = this.limiter.process(mix, n);
    this.samples += n;
    return out;
  }
}
