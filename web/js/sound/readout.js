// The readout engine: a port of sonify/synth.py (ChordVoices, Drones,
// Engine). Same interface as the ambient engine: token / release / resume /
// warm / process.
import {
  OneShots, PingPong, FDNReverb, Filter, Limiter, Noise, TWO_PI, bandpass, clip, db, linspace, midiHz, mix32,
  panGains, pairwiseSum, powN, trunc, zeros2,
} from "./dsp.js";

export function tokenNote(tokenId, cfg) {
  const c = cfg.chord, scale = c.scale;
  const n = scale.length * c.octaves + 1;
  const deg = mix32(tokenId) % n;
  const octv = Math.floor(deg / scale.length), step = deg % scale.length;
  return c.base_note + 12.0 * octv + scale[step];
}

export const tokenSide = (tokenId) => (mix32((tokenId ^ 0x5bd1e995) >>> 0) & 1 ? 1.0 : -1.0);

// numpy argmax over a subset of indices: the first maximum.
function argmaxOf(idx, f) {
  let best = idx[0], bv = f(best);
  for (const i of idx) {
    const v = f(i);
    if (v > bv) { best = i; bv = v; }
  }
  return best;
}

// --------------------------------------------------------------------- chord
class ChordVoices {
  static N_SUB = 7;

  constructor(cfg, sr) {
    const c = cfg.chord, t = cfg.timbre;
    this.sr = sr;
    const V = c.max_voices;
    this.V = V;
    this.freq = new Float64Array(V);
    this.amp = new Float64Array(V);
    this.pan = new Float64Array(V);
    this.age = new Float64Array(V);
    this.rel = new Float64Array(V).fill(-1.0);
    this.on = new Uint8Array(V);
    this.phase = Array.from({ length: V }, () => new Float64Array(ChordVoices.N_SUB));
    this.att = c.attack_ms * sr / 1000;
    this.dec = c.decay_ms * sr / 1000;
    this.sus = c.sustain;
    this.reltau = c.release_ms * sr / 1000;
    this.t = t;
  }

  add(f, a, pan) {
    let i = this.on.indexOf(0);
    if (i < 0) {
      const all = [...this.on.keys()], released = all.filter((k) => this.rel[k] >= 0);
      i = released.length ? argmaxOf(released, (k) => this.age[k] - this.rel[k]) : argmaxOf(all, (k) => this.age[k]);
    }
    this.freq[i] = f; this.amp[i] = a; this.pan[i] = pan;
    this.age[i] = 0.0; this.rel[i] = -1.0; this.on[i] = 1;
    this.phase[i].fill(0.0);
  }

  release() {
    for (let v = 0; v < this.V; v++) if (this.on[v] && this.rel[v] < 0) this.rel[v] = this.age[v];
  }

  process(n, e0, e1) {
    const out = zeros2(n);
    const idx = [];
    for (let v = 0; v < this.V; v++) if (this.on[v]) idx.push(v);
    if (!idx.length) return out;
    const t = this.t, sr = this.sr;
    const e = linspace(e0, e1, n);
    const ratios = Array.from({ length: 7 }, () => new Float64Array(n));
    const ih = new Float64Array(n), ii = new Float64Array(n), dg = new Float64Array(n);
    const pg0 = new Float64Array(n), pg1 = new Float64Array(n), norm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const det = Math.pow(2.0, (t.detune_cents * e[i]) / 1200.0);
      ratios[0][i] = ratios[1][i] = 1.0;
      ratios[2][i] = t.fm_noisy_ratio;
      ratios[3][i] = det;
      ratios[4][i] = 1.0 / det;
      ratios[5][i] = t.partials[0];
      ratios[6][i] = t.partials[1];
      ih[i] = t.fm_clean_index * (1.0 - e[i]);
      ii[i] = t.fm_noisy_index * e[i];
      dg[i] = t.detune_gain * e[i];
      pg0[i] = t.partial_gains[0] * e[i];
      pg1[i] = t.partial_gains[1] * e[i];
      norm[i] = Math.sqrt(1.0 + 2.0 * (dg[i] * dg[i]) + (pg0[i] * pg0[i] + pg1[i] * pg1[i]));
    }
    const ph = Array.from({ length: 7 }, () => new Float64Array(n));
    for (const v of idx) {
      const f = this.freq[v];
      for (let k = 0; k < 7; k++) {
        const p0 = this.phase[v][k], rk = ratios[k], pk = ph[k];
        let c = 0.0;
        for (let i = 0; i < n; i++) {
          c = i === 0 ? (f * rk[i]) / sr : c + (f * rk[i]) / sr;
          pk[i] = p0 + c;
        }
        this.phase[v][k] = pk[n - 1] % 1.0;
      }
      const age0 = this.age[v], rel = this.rel[v];
      const [gl, gr] = panGains(this.pan[v]);
      const amp = this.amp[v];
      for (let i = 0; i < n; i++) {
        const age = age0 + i;
        let env = (1.0 - Math.exp(-age / this.att)) * (this.sus + (1.0 - this.sus) * Math.exp(-age / this.dec));
        if (rel >= 0) env = env * Math.exp(-Math.max(age - rel, 0.0) / this.reltau);
        const p = (k) => TWO_PI * ph[k][i];
        let s = Math.sin(p(0) + ih[i] * Math.sin(p(1)) + ii[i] * Math.sin(p(2)));
        s += dg[i] * (Math.sin(p(3)) + Math.sin(p(4)));
        s += pg0[i] * Math.sin(p(5)) + pg1[i] * Math.sin(p(6));
        s /= norm[i];
        const y = amp * env * s;
        out[0][i] += gl * y;
        out[1][i] += gr * y;
      }
      this.age[v] += n;
      if (this.rel[v] >= 0 && this.age[v] - this.rel[v] > 7.0 * this.reltau) this.on[v] = 0;
    }
    return out;
  }
}

// -------------------------------------------------------------------- drones
class Drones {
  constructor(cfg, nBands, sr) {
    const d = cfg.drones;
    this.sr = sr;
    this.d = d;
    const notes = [...d.notes];
    while (notes.length < nBands) notes.push(notes[notes.length - d.notes.length] + 12);
    this.f = notes.slice(0, nBands).map(midiHz);
    const pans = [...d.pans, ...new Array(nBands).fill(0.0)];
    this.pan = pans.slice(0, nBands);
    this.H = d.harmonics;
    this.phase = Array.from({ length: nBands }, () => new Float64Array(2));
    this.nBands = nBands;
  }

  process(n, act0, act1, drift0, drift1) {
    const d = this.d, sr = this.sr, H = this.H;
    const out = zeros2(n);
    const cents = new Float64Array(n), r = new Float64Array(n);
    const drift = linspace(drift0, drift1, n);
    for (let i = 0; i < n; i++) {
      cents[i] = d.detune_cents + d.drift_cents * (drift[i] * drift[i]);
      r[i] = Math.pow(2.0, cents[i] / 2400.0);
    }
    const ph = new Float64Array(n), s = new Float64Array(n), w = new Float64Array(H), w2 = new Float64Array(H);
    for (let b = 0; b < this.nBands; b++) {
      const a = linspace(act0[b], act1[b], n);
      const lvl = new Float64Array(n);
      for (let i = 0; i < n; i++) lvl[i] = db(d.gain_db) * (d.floor + (1.0 - d.floor) * powN(clip(a[i], 0, 1), d.curve));
      const bright = d.bright_min + (d.bright_max - d.bright_min) * clip(0.5 * (act0[b] + act1[b]), 0, 1);
      for (let h = 0; h < H; h++) {
        const hh = h + 1;
        w[h] = (1.0 / hh) / (1.0 + Math.pow(hh / bright, 4));
      }
      for (let h = 0; h < H; h++) w2[h] = w[h] * w[h];
      const wn = Math.sqrt(pairwiseSum(w2));
      for (let h = 0; h < H; h++) w[h] /= wn;
      for (let c = 0; c < 2; c++) {
        const side = c === 0 ? -1.0 : 1.0;
        let acc = 0.0;
        for (let i = 0; i < n; i++) {
          const ratio = c === 0 ? r[i] : 1.0 / r[i];
          const inc = this.f[b] * ratio / sr * 1.0;
          acc = i === 0 ? inc : acc + inc;
          ph[i] = this.phase[b][c] + acc;
        }
        this.phase[b][c] = ph[n - 1] % 1.0;
        for (let i = 0; i < n; i++) {
          let v = 0.0;
          for (let h = 0; h < H; h++) v += w[h] * Math.sin(TWO_PI * (h + 1) * ph[i]);
          s[i] = v;
        }
        const [gl, gr] = panGains(this.pan[b] + 0.5 * side);
        for (let i = 0; i < n; i++) {
          out[0][i] += gl * lvl[i] * s[i];
          out[1][i] += gr * lvl[i] * s[i];
        }
      }
    }
    return out;
  }
}

// -------------------------------------------------------------------- engine
export class ReadoutEngine {
  // bundle: web/model/sound.json (clicks: numpy's accent-click noise per note,
  // for the shipped chord's notes).
  constructor(cfg, nBands, bundle, { noise = null, limiterZi = null } = {}) {
    this.cfg = cfg;
    this.bundle = bundle;
    this.sr = cfg.synth.sample_rate;
    this.block = cfg.synth.block;
    this.en = cfg.enable;
    this.nBands = nBands;
    this.chord = new ChordVoices(cfg, this.sr);
    this.drones = new Drones(cfg, nBands, this.sr);
    this.delay = new PingPong(cfg.echo, this.sr, this.block);
    this.reverb = new FDNReverb(cfg.echo, this.sr, this.block);
    this.limiter = new Limiter(cfg.master, this.sr, limiterZi);
    this.noise = noise ?? new Noise(cfg.synth.seed);
    const t = cfg.timbre;
    const [nb, na] = bandpass(t.noise_hz, t.noise_q, this.sr);
    this.nfilt = new Filter(nb, na, 2);
    this.oneshots = new OneShots();
    this.accentCache = new Map();
    this.ending = false;
    this.fade = 1.0;
    this.fadeTau = cfg.master.end_fade_s * this.sr;
    this.fadeinTau = 0.05 * this.sr;
  }

  token(rec, ctrl, isPrompt = false, gain = 1.0) {
    const cfg = this.cfg, c = cfg.chord, pb = cfg.playback;
    this.chord.release();
    let ids = [...rec.topk.ids], ps = [...rec.topk.p];
    if (!ids.includes(rec.id)) { ids.push(rec.id); ps.push(rec.p); }
    if (!this.en.chord || (isPrompt && !pb.prompt_chord)) { ids = [rec.id]; ps = [1.0]; }
    const w = ps.map((p) => Math.pow(Math.max(p, 1e-6), c.prob_gamma));
    w[ids.indexOf(rec.id)] *= c.chosen_boost;
    const wn = Math.sqrt(pairwiseSum(w.map((x) => x * x)));
    for (let i = 0; i < w.length; i++) w[i] /= wn;

    const drift = this.en.drift ? (ctrl.drift ?? 0.0) : 0.0;
    const dc = cfg.drift, thr = dc.pan_threshold;
    const jump = Math.pow(Math.max(0.0, (drift - thr) / (1.0 - thr)), dc.pan_curve);
    const pan0 = tokenSide(rec.id) * dc.pan_width * jump;
    const spread = c.pan_spread, k = ids.length, g = db(c.gain_db) * gain, half = Math.max(1, Math.floor(k / 2));
    const played = { notes: [], accent: null, melody: tokenNote(rec.id, cfg) };
    ids.forEach((tid, r) => {
      const off = spread * Math.floor((r + 1) / 2) / half * (r % 2 ? 1.0 : -1.0);
      const note = tokenNote(tid, cfg);
      this.chord.add(midiHz(note), g * w[r], pan0 + off);
      played.notes.push([note, g * w[r], pan0 + off]);
    });

    const acc = ctrl.accent ?? 0.0;
    if (this.en.accent && acc > 0 && (!isPrompt || pb.prompt_accents)) {
      const note = tokenNote(rec.id, cfg) + 12.0 * cfg.accent.octave;
      const wave = this.accentWave(note), s = db(cfg.accent.gain_db) * acc * gain;
      const [gl, gr] = panGains(pan0);
      const L = new Float64Array(wave.length), R = new Float64Array(wave.length);
      for (let i = 0; i < wave.length; i++) {
        const v = wave[i] * s;
        L[i] = gl * v;
        R[i] = gr * v;
      }
      this.oneshots.add(L, R);
      played.accent = [note, acc * gain];
    }
    return played;
  }

  release(final = false) {
    this.chord.release();
    this.ending = this.ending || final;
  }

  resume() {
    this.ending = false;
  }

  // Make every accent wave now, not in the audio callback.
  warm() {
    const c = this.cfg.chord, n = c.scale.length * c.octaves + 1;
    for (let deg = 0; deg < n; deg++) {
      const note = c.base_note + 12.0 * Math.floor(deg / c.scale.length) + c.scale[deg % c.scale.length];
      this.accentWave(note + 12.0 * this.cfg.accent.octave);
    }
  }

  accentWave(note) {
    if (this.accentCache.has(note)) return this.accentCache.get(note);
    const a = this.cfg.accent, sr = this.sr, f = midiHz(note);
    const dur = 4 * Math.max(...a.decays_ms) / 1000;
    const N = trunc(dur * sr);
    const y = new Float64Array(N);
    a.ratios.forEach((ratio, j) => {
      if (f * ratio < 0.45 * sr) {
        const amp = a.amps[j], dec = a.decays_ms[j] / 1000;
        for (let i = 0; i < N; i++) {
          const t = i / sr;
          y[i] += amp * Math.sin(TWO_PI * f * ratio * t) * Math.exp(-t / dec);
        }
      }
    });
    const nclick = trunc(a.click_ms * sr / 1000), seed = trunc(note * 100);
    // numpy's noise for the notes the shipped chord reaches (as Python's
    // render); a note only the page's settings reach gets the JS noise.
    let raw = this.bundle.clicks[String(seed)];
    if (!raw || raw.length !== nclick) {
      const nz = new Noise(seed);
      raw = Array.from({ length: nclick }, () => nz.normal());
    }
    let prev = 0.0;
    for (let k = 0; k < nclick; k++) {
      const hann = 0.5 + 0.5 * Math.cos(Math.PI * (1 - nclick + 2 * k) / (nclick - 1));
      const cl = raw[k] * hann;
      y[k] += a.click_gain * (cl - prev);
      prev = cl;
    }
    let peak = 0.0;
    for (let i = 0; i < N; i++) {
      y[i] *= Math.min(1.0, (i / sr) / 0.001);
      peak = Math.max(peak, Math.abs(y[i]));
    }
    for (let i = 0; i < N; i++) y[i] /= peak;
    this.accentCache.set(note, y);
    return y;
  }

  // One block. ctrl: name -> [value at block start, at block end].
  process(n, ctrl) {
    const cfg = this.cfg, t = cfg.timbre, ec = cfg.echo;
    const c = (name, dflt = 0.0) => ctrl[name] ?? [dflt, dflt];
    let e0 = 0.0, e1 = 0.0;
    if (this.en.timbre) [e0, e1] = c("entropy").map((v) => Math.pow(clip(v, 0, 1), t.curve));
    const chord = this.chord.process(n, e0, e1);

    const en = linspace(e0, e1, n);
    const noise = zeros2(n);
    this.noise.fill(noise[0], noise[1], n);
    this.nfilt.run(0, noise[0], noise[0], n);
    this.nfilt.run(1, noise[1], noise[1], n);
    const ng = db(t.noise_gain_db);
    for (let i = 0; i < n; i++) {
      const m = ng * powN(en[i], t.noise_curve) * 3.0;
      noise[0][i] *= m;
      noise[1][i] *= m;
    }
    const accent = this.oneshots.process(n);

    let drones;
    if (this.en.drones) {
      const a0 = [], a1 = [];
      for (let b = 0; b < this.nBands; b++) {
        const v = c(`band${b}`, 0.5);
        a0.push(v[0]);
        a1.push(v[1]);
      }
      const [d0, d1] = this.en.drift ? c("drift") : [0.0, 0.0];
      drones = this.drones.process(n, a0, a1, d0, d1);
    } else {
      drones = zeros2(n);
    }

    // The end fade (and live mode's fade back in), before the drones reach
    // the reverb: faded after it, the reverb went on being fed and left a
    // faint wash after the final release that never stopped.
    if (this.ending || this.fade < 1.0) {
      const [target, tau] = this.ending ? [0.0, this.fadeTau] : [1.0, this.fadeinTau];
      let f1 = target + (this.fade - target) * Math.exp(-n / tau);
      if (!this.ending && f1 > 0.9999) f1 = 1.0;
      const ramp = linspace(this.fade, f1, n);
      this.fade = f1;
      for (let ch = 0; ch < 2; ch++) {
        for (let i = 0; i < n; i++) {
          noise[ch][i] *= ramp[i];
          drones[ch][i] *= ramp[i];
        }
      }
    }

    let echo, verb, wet;
    if (this.en.echo) {
      const [r0, r1] = c("reach").map((v) => clip(v, 0, 1));
      const ra = clip(c("reach_abs")[1], 0, 1);
      const fa = ec.delay_from_abs;
      const dpos = fa * ra + (1 - fa) * r1;
      const dtime = (ec.delay_min_ms + (ec.delay_max_ms - ec.delay_min_ms) * dpos) / 1000;
      const fbk = (r) => ec.feedback_min + (ec.feedback_max - ec.feedback_min) * r;
      const rl = linspace(r0, r1, n);
      const src = zeros2(n), sent = zeros2(n);
      for (let i = 0; i < n; i++) {
        const send = ec.send_max * powN(rl[i], ec.send_curve);
        for (let ch = 0; ch < 2; ch++) {
          src[ch][i] = chord[ch][i] + accent[ch][i];
          sent[ch][i] = src[ch][i] * send;
        }
      }
      echo = this.delay.process(sent, n, dtime, fbk(r0), fbk(r1));
      const vin = zeros2(n);
      for (let i = 0; i < n; i++) {
        const rsend = ec.reverb_send_min + (ec.reverb_send_max - ec.reverb_send_min) * rl[i];
        for (let ch = 0; ch < 2; ch++) vin[ch][i] = src[ch][i] * rsend + 0.4 * echo[ch][i] + 0.15 * drones[ch][i];
      }
      verb = this.reverb.process(vin, n);
      wet = zeros2(n);
      const wg = db(ec.wet_gain_db);
      for (let ch = 0; ch < 2; ch++) for (let i = 0; i < n; i++) wet[ch][i] = wg * (echo[ch][i] + verb[ch][i]);
    } else {
      wet = zeros2(n);
    }

    const mg = db(cfg.master.gain_db), mix = zeros2(n);
    for (let ch = 0; ch < 2; ch++) {
      for (let i = 0; i < n; i++) {
        mix[ch][i] = (chord[ch][i] + noise[ch][i] + accent[ch][i] + drones[ch][i] + wet[ch][i]) * mg;
      }
    }
    return this.limiter.process(mix, n);
  }
}
