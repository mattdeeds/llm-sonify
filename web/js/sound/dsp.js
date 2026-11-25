// DSP building blocks: a line-by-line port of sonify/synth.py's helpers,
// PingPong, FDNReverb and Limiter. Float64 throughout, and numpy's
// operation order where it matters (linspace, pairwise sums, lfilter), so a
// render matches Python's to within rounding. Pure ES module: it runs in
// Node (the checks), in an AudioWorklet and on the main thread.

export const TWO_PI = 2.0 * Math.PI;

export const db = (x) => Math.pow(10.0, x / 20.0);
export const midiHz = (m) => 440.0 * Math.pow(2.0, (m - 69.0) / 12.0);
export const clip = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

// numpy's `array ** e`: squares and square roots take exact fast paths.
export function powN(x, e) {
  if (e === 2) return x * x;
  if (e === 0.5) return Math.sqrt(x);
  if (e === 1) return x;
  return Math.pow(x, e);
}

// Python's int(x) for floats.
export const trunc = Math.trunc;

// Python's x % m for an int x and a positive m.
export const mod = (x, m) => ((x % m) + m) % m;

// synth._mix32: a fixed 32-bit integer hash.
export function mix32(x) {
  x = x >>> 0;
  x = Math.imul((x ^ (x >>> 16)) >>> 0, 0x7feb352d) >>> 0;
  x = Math.imul((x ^ (x >>> 15)) >>> 0, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

// numpy's pairwise summation (np.sum, np.add.reduce of a contiguous row).
export function pairwiseSum(a, start = 0, n = a.length - start) {
  if (n < 8) {
    let res = 0.0;
    for (let i = 0; i < n; i++) res += a[start + i];
    return res;
  }
  if (n <= 128) {
    const r = [a[start], a[start + 1], a[start + 2], a[start + 3], a[start + 4], a[start + 5], a[start + 6], a[start + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (let j = 0; j < 8; j++) r[j] += a[start + i + j];
    }
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[start + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return pairwiseSum(a, start, n2) + pairwiseSum(a, start + n2, n - n2);
}

// np.linspace(a, b, n, endpoint=False)[i] = i * ((b - a) / n) + a
export function linspace(a, b, n, out = new Float64Array(n)) {
  const step = (b - a) / n;
  for (let i = 0; i < n; i++) out[i] = i * step + a;
  return out;
}

// synth._pan_gains: equal-power pan, [left, right].
export function panGains(pan) {
  const th = (clip(pan, -1.0, 1.0) + 1.0) * (Math.PI / 4.0);
  return [Math.cos(th), Math.sin(th)];
}

export function onepoleLP(hz, sr) {
  const a = Math.exp(-TWO_PI * hz / sr);
  return [[1.0 - a], [1.0, -a]];
}

export function bandpass(hz, q, sr) {
  const w = TWO_PI * hz / sr;
  const alpha = Math.sin(w) / (2.0 * q);
  const b = [alpha, 0.0, -alpha], a = [1.0 + alpha, -2.0 * Math.cos(w), 1.0 - alpha];
  return [b.map((x) => x / a[0]), a.map((x) => x / a[0])];
}

// scipy.signal.lfilter (direct form II transposed), one state per channel.
export class Filter {
  constructor(b, a, nch, zi = null) {
    if (a[0] !== 1.0) throw new Error("Filter: a[0] must be 1");
    const K = Math.max(b.length, a.length);
    this.b = Float64Array.from({ length: K }, (_, i) => b[i] ?? 0.0);
    this.a = Float64Array.from({ length: K }, (_, i) => a[i] ?? 0.0);
    this.K = K;
    this.z = Array.from({ length: nch }, () => new Float64Array(K - 1));
    if (zi) this.z.forEach((z) => z.set(zi));
  }

  // y = filter(x) for channel ch, n samples (x and y may be the same array).
  run(ch, x, y, n) {
    const { b, a, K } = this, z = this.z[ch];
    for (let k = 0; k < n; k++) {
      const xn = x[k];
      const yn = z[0] + b[0] * xn;
      for (let i = 0; i < K - 2; i++) z[i] = z[i + 1] + xn * b[i + 1] - yn * a[i + 1];
      z[K - 2] = xn * b[K - 1] - yn * a[K - 1];
      y[k] = yn;
    }
    return y;
  }
}

export const zeros2 = (n) => [new Float64Array(n), new Float64Array(n)];

// ------------------------------------------------------------------ echo
// Stereo ping-pong delay with a gliding delay time and damped feedback.
export class PingPong {
  constructor(e, sr, block) {
    this.sr = sr;
    this.M = trunc(e.delay_max_ms * sr / 1000) + 2 * block + 8;
    this.buf = zeros2(this.M);
    this.w = 0;
    this.d = e.delay_min_ms * sr / 1000;
    this.glide = e.delay_glide_ms * sr / 1000;
    const [b, a] = onepoleLP(e.damping_hz, sr);
    this.filt = new Filter(b, a, 2);
    if (!(this.d > block)) throw new Error("delay_min_ms must exceed one block");
    this.read = null;
  }

  // x: [L, R] (n samples). Returns the delayed signal [L, R].
  process(x, n, dTargetS, fb0, fb1) {
    const { M, buf, sr } = this;
    const dEnd = this.d + (dTargetS * sr - this.d) * (1.0 - Math.exp(-n / this.glide));
    const dStep = (dEnd - this.d) / n, d0 = this.d;
    this.d = dEnd;
    const read = zeros2(n), damped = zeros2(n);
    for (let i = 0; i < n; i++) {
      const pos = (this.w + i) - (i * dStep + d0);
      const i0 = Math.floor(pos), fr = pos - i0;
      const j0 = mod(i0, M), j1 = mod(i0 + 1, M);
      read[0][i] = buf[0][j0] * (1.0 - fr) + buf[0][j1] * fr;
      read[1][i] = buf[1][j0] * (1.0 - fr) + buf[1][j1] * fr;
    }
    this.filt.run(0, read[0], damped[0], n);
    this.filt.run(1, read[1], damped[1], n);
    const fbStep = (fb1 - fb0) / n;
    for (let i = 0; i < n; i++) {
      const fb = i * fbStep + fb0, j = (this.w + i) % M;
      buf[0][j] = x[0][i] + fb * damped[1][i]; // L feeds R, R feeds L
      buf[1][j] = x[1][i] + fb * damped[0][i];
    }
    this.w = (this.w + n) % M;
    return read;
  }
}

export class FDNReverb {
  static LENGTHS = [1559, 1801, 2053, 2311, 2591, 2833, 3079, 3343];

  constructor(e, sr, block) {
    const scale = sr / 48000.0;
    this.L = FDNReverb.LENGTHS.map((l) => trunc(l * scale));
    const nL = this.L.length;
    if (Math.min(...this.L) <= block) throw new Error("FDN delay shorter than a block");
    this.M = Math.max(...this.L) + block + 8;
    this.buf = Array.from({ length: nL }, () => new Float64Array(this.M));
    this.w = 0;
    this.g = this.L.map((l) => Math.pow(10.0, (-3.0 * l) / (sr * e.reverb_rt60_s)));
    let H = [[1.0]];
    while (H.length < nL) {
      H = [...H.map((r) => [...r, ...r]), ...H.map((r) => [...r, ...r.map((v) => -v)])];
    }
    const s = Math.sqrt(nL);
    this.H = H.map((r) => r.map((v) => v / s));
    const [b, a] = onepoleLP(e.reverb_damping_hz, sr);
    this.filt = new Filter(b, a, nL);
  }

  process(x, n) {
    const { L, M, buf, g, H } = this, nL = L.length;
    const read = Array.from({ length: nL }, () => new Float64Array(n));
    const dg = Array.from({ length: nL }, () => new Float64Array(n));
    for (let k = 0; k < nL; k++) {
      for (let i = 0; i < n; i++) read[k][i] = buf[k][mod(this.w - L[k] + i, M)];
      this.filt.run(k, read[k], dg[k], n);
      for (let i = 0; i < n; i++) dg[k][i] *= g[k];
    }
    for (let k = 0; k < nL; k++) {
      const Hk = H[k], bk = buf[k], xk = x[k % 2];
      for (let i = 0; i < n; i++) {
        let fb = 0.0;
        for (let j = 0; j < nL; j++) fb += Hk[j] * dg[j][i];
        bk[(this.w + i) % M] = fb + xk[i] * 0.5;
      }
    }
    this.w = (this.w + n) % M;
    const out = zeros2(n), q = 2.0 / nL;
    for (let i = 0; i < n; i++) {
      let l = read[0][i], r = read[1][i];
      for (let k = 2; k < nL; k += 2) {
        l += read[k][i];
        r += read[k + 1][i];
      }
      out[0][i] = l * q;
      out[1][i] = r * q;
    }
    return out;
  }
}

// Lookahead peak limiter (synth.Limiter); output delayed by L samples.
export class Limiter {
  constructor(m, sr, zi) {
    this.ceil = db(m.ceiling_dbfs);
    this.L = Math.max(2, trunc(m.lookahead_ms * sr / 1000));
    const L = this.L;
    this.tailX = zeros2(L);
    this.tailReq = new Float64Array(L).fill(1.0);
    this.tailGmin = new Float64Array(L - 1).fill(1.0);
    const a = Math.exp(-1.0 / (m.release_ms * sr / 1000));
    this.filt = new Filter([1.0 - a], [1.0, -a], 1, [zi ?? a]);
    this.clipped = 0;
    this.minGain = 1.0;
  }

  process(x, n) {
    const L = this.L, ceil = this.ceil;
    const P = [new Float64Array(L + n), new Float64Array(L + n)];
    P[0].set(this.tailX[0]); P[0].set(x[0], L);
    P[1].set(this.tailX[1]); P[1].set(x[1], L);
    const req = new Float64Array(L + n);
    req.set(this.tailReq);
    for (let i = 0; i < n; i++) {
      const peak = Math.max(Math.abs(x[0][i]), Math.abs(x[1][i]));
      req[L + i] = Math.min(1.0, ceil / Math.max(peak, 1e-12));
    }
    const gAll = new Float64Array(L - 1 + n);
    gAll.set(this.tailGmin);
    for (let k = 0; k < n; k++) {
      let m = req[k];
      for (let j = 1; j < L; j++) if (req[k + j] < m) m = req[k + j];
      gAll[L - 1 + k] = m;
    }
    const c = new Float64Array(gAll.length + 1);
    for (let j = 0; j < gAll.length; j++) c[j + 1] = c[j] + gAll[j];
    const box = new Float64Array(n), slow = new Float64Array(n);
    for (let k = 0; k < n; k++) box[k] = (c[L + k] - c[k]) / L;
    this.filt.run(0, box, slow, n);
    const y = zeros2(n), hard = ceil * (1 + 1e-9);
    for (let k = 0; k < n; k++) {
      const g = Math.min(box[k], slow[k]);
      if (g < this.minGain) this.minGain = g;
      for (let ch = 0; ch < 2; ch++) {
        let v = P[ch][k] * g;
        if (Math.abs(v) > ceil) {
          if (Math.abs(v) > hard) this.clipped++;
          v = clip(v, -ceil, ceil);
        }
        y[ch][k] = v;
      }
    }
    this.tailX = [P[0].slice(n), P[1].slice(n)];
    this.tailReq = req.slice(n);
    this.tailGmin = gAll.slice(gAll.length - (L - 1));
    return y;
  }
}

// ----------------------------------------------------------------- noise
// White noise, standard normal: xoshiro128** and Box-Muller. (Python uses
// numpy's generator; the checks feed numpy's stream through ArrayNoise.)
export class Noise {
  constructor(seed) {
    let s = (seed >>> 0) || 1;
    const next = () => { // splitmix32
      s = (s + 0x9e3779b9) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.s = Uint32Array.of(next(), next(), next(), next());
    this.spare = null;
  }

  u32() {
    const s = this.s;
    const r = Math.imul(((Math.imul(s[1], 5) << 7) | (Math.imul(s[1], 5) >>> 25)) >>> 0, 9) >>> 0;
    const t = s[1] << 9;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 11) | (s[3] >>> 21);
    return r;
  }

  uniform() { // (0, 1]
    return ((this.u32() >>> 5) * 67108864 + (this.u32() >>> 6) + 1) / 9007199254740992;
  }

  normal() {
    if (this.spare !== null) {
      const v = this.spare;
      this.spare = null;
      return v;
    }
    const r = Math.sqrt(-2.0 * Math.log(this.uniform())), th = TWO_PI * this.uniform();
    this.spare = r * Math.sin(th);
    return r * Math.cos(th);
  }

  // numpy's rng.standard_normal((2, n)) layout: n for the left, then n for the right.
  fill(L, R, n) {
    for (let i = 0; i < n; i++) L[i] = this.normal();
    for (let i = 0; i < n; i++) R[i] = this.normal();
  }
}

export class ArrayNoise {
  constructor(values) {
    this.v = values;
    this.i = 0;
  }

  fill(L, R, n) {
    if (this.i + 2 * n > this.v.length) throw new Error("ArrayNoise: out of samples");
    for (let i = 0; i < n; i++) L[i] = this.v[this.i++];
    for (let i = 0; i < n; i++) R[i] = this.v[this.i++];
  }
}

// One-shot waves (accents, chimes) playing out block by block.
export class OneShots {
  constructor() {
    this.items = [];
  }

  add(L, R) {
    this.items.push({ pos: 0, L, R });
  }

  process(n) {
    const out = zeros2(n), keep = [];
    for (const it of this.items) {
      const m = Math.min(n, it.L.length - it.pos);
      for (let i = 0; i < m; i++) {
        out[0][i] += it.L[it.pos + i];
        out[1][i] += it.R[it.pos + i];
      }
      it.pos += n;
      if (it.pos < it.L.length) keep.push(it);
    }
    this.items = keep;
    return out;
  }
}
