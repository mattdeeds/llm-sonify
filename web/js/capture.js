// Per-token records from the graph's outputs: the browser twin of
// sonify/capture.py (Capturer.run, _record, _ctx_step). Same fields, same
// meaning, so a browser trace can be normalized, rendered and compared by
// the Python side.

export function cosineDistance(a, b) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return 1 - ab / (Math.max(Math.sqrt(aa), 1e-8) * Math.max(Math.sqrt(bb), 1e-8));
}

// First index of the maximum (torch.argmax picks the first too).
export function argmax(row) {
  let best = 0;
  for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
  return best;
}

// The k largest entries of row, largest first: [{i, v}].
function topk(row, k) {
  const top = [];
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    if (top.length === k && v <= top[k - 1].v) continue;
    let j = Math.min(top.length, k - 1);
    if (top.length < k) top.push(null);
    while (j > 0 && top[j - 1].v < v) {
      top[j] = top[j - 1];
      j--;
    }
    top[j] = { i, v };
  }
  return top;
}

export class Recorder {
  // man: web/model/manifest.json; decode: ids -> text.
  constructor(man, decode) {
    this.man = man;
    this.decode = decode;
    this.ema = null;
  }

  reset() {
    this.ema = null;
  }

  // Cosine distance of a mid-layer vector from the running average of the
  // earlier positions, then fold it in (capture.Capturer._ctx_step).
  ctxStep(mid) {
    if (this.ema === null) {
      this.ema = Float64Array.from(mid);
      return 0;
    }
    const d = cosineDistance(mid, this.ema);
    const a = this.man.capture.drift_ema;
    for (let i = 0; i < mid.length; i++) this.ema[i] = a * this.ema[i] + (1 - a) * mid[i];
    return d;
  }

  // f: one step's outputs (typed arrays) + f.Q; qi: query index in it.
  vec(f, key, qi) {
    const D = this.man.hidden_size;
    return f[key].subarray(qi * D, (qi + 1) * D);
  }

  record(f, qi, pos, tokenId, phase, prev, t, driftCtx) {
    const { vocab_size: V, n_layers: L } = this.man;
    const row = f.logp.subarray(qi * V, (qi + 1) * V);
    const lp = row[tokenId];
    let entropy = 0, rank = 0;
    for (let v = 0; v < V; v++) {
      const x = row[v];
      entropy -= Math.exp(x) * x;
      if (x > lp) rank++;
    }
    const top = topk(row, this.man.capture.top_k);
    const rec = {
      type: "token",
      pos,
      phase,
      id: tokenId,
      text: this.decode([tokenId]),
      t,
      entropy,
      surprisal: -lp,
      p: Math.exp(lp),
      rank,
      topk: {
        ids: top.map((e) => e.i),
        text: top.map((e) => this.decode([e.i])),
        p: top.map((e) => Math.exp(e.v)),
      },
    };
    for (const key of this.man.layer_outputs) {
      const a = f[key], vals = new Array(L);
      for (let l = 0; l < L; l++) vals[l] = Number(a[l * f.Q + qi]);
      rec[key] = vals;
    }
    if (prev === null) {
      rec.drift = rec.drift_pre = 0;
    } else {
      rec.drift = cosineDistance(this.vec(f, "post", qi), prev.post);
      rec.drift_pre = cosineDistance(this.vec(f, "pre", qi), prev.pre);
    }
    rec.drift_ctx = driftCtx;
    return rec;
  }

  // The pre/post vectors of position qi, copied (the next step reuses buffers).
  prevOf(f, qi) {
    return { pre: Float32Array.from(this.vec(f, "pre", qi)), post: Float32Array.from(this.vec(f, "post", qi)) };
  }
}
