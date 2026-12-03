// The page's pictures, as SVG: the score (the last tokens heard, one column
// each, one lane per measurement, the notes the engine played), the patch
// (each measurement and the sound it drives in the chosen style), the taps
// (where in the model each measurement is read) and the two clocks (the
// model writes ahead; the sound keeps a steady pace).
import { playbackRate } from "./sound/features.js";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
export const bin = (e) => Math.max(0, Math.min(4, Math.floor((e ?? 0) * 5)));
const PC = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const noteName = (m) => PC[((m % 12) + 12) % 12] + (Math.floor(m / 12) - 1);
const clamp01 = (v) => Math.max(0, Math.min(1, v ?? 0));

// What each lane drives, per style.
const SOUND = {
  ambient: { unsure: "off the chord, blurred", notes: "melody, halo of guesses", surprise: "chime", layers: "pad",
             reach: "echo, recall", drift: "chord changes" },
  readout: { unsure: "rough timbre", notes: "chord of the top 6", surprise: "pluck", layers: "drones",
             reach: "echo", drift: "stereo jumps" },
};

function noteRange(style, cfg) {
  if (style === "readout") {
    const c = cfg.chord;
    return [c.base_note - 2, c.base_note + 12 * c.octaves + 2];
  }
  const a = cfg.ambient, rs = [a.melody.range, a.halo.range, a.recall.range];
  return [Math.min(...rs.map((r) => r[0])) - 2, Math.max(...rs.map((r) => r[1])) + 2];
}

const tonicOf = (style, cfg) => (style === "readout" ? cfg.chord.base_note : cfg.ambient.key.tonic);
const driftRef = (style, cfg) => (style === "readout" ? cfg.drift.pan_threshold : cfg.ambient.harmony.drift_floor);

// cols: [{text, ctrl, played}], oldest first; the last n are drawn, filling
// from the left. now: highlight the newest column.
export function drawScore(svg, cols, style, cfg, { n = 16, now = false } = {}) {
  const W = 1100, L = 168, R = 10, cw = (W - L - R) / n;
  const x = (i) => L + i * cw, xc = (i) => L + (i + 0.5) * cw;
  const [lo, hi] = noteRange(style, cfg), tonic = tonicOf(style, cfg);
  const BAR = 38, ROW = 4.4, DRH = 11;
  const Y = { tok: 22, unsure: 46 };
  Y.notes = Y.unsure + BAR + 20;
  Y.surprise = Y.notes + (hi - lo) * ROW + 30;
  Y.layers = Y.surprise + 24;
  Y.reach = Y.layers + 4 * DRH + 20;
  Y.drift = Y.reach + BAR + 26;
  const TOTAL = Y.drift + BAR + 14;
  const S = SOUND[style], view = cols.slice(-n), o = [];

  if (now && view.length) {
    const i = view.length - 1;
    o.push(`<rect class="hl" x="${x(i) + 1}" y="${Y.tok - 16}" width="${cw - 2}" height="${TOTAL - Y.tok + 12}" rx="3"/>`);
  }
  const lane = (name, sub, top) => { // a lane's name, and what it drives
    o.push(`<text class="lane-name" x="0" y="${top + 12}">${name}</text>`);
    o.push(`<text class="lane-sig" x="0" y="${top + 27}">${esc(sub)}</text>`);
  };
  o.push(`<text class="lane-name" x="0" y="${Y.tok}">Token</text>`);
  lane("Unsure", `→ ${S.unsure}`, Y.unsure);
  lane("Notes", `→ ${S.notes}`, Y.notes);
  lane("Surprise", `→ ${S.surprise}`, Y.surprise - 12);
  lane("Layers", `→ ${S.layers}`, Y.layers);
  lane("Reach", `→ ${S.reach}`, Y.reach);
  lane("Drift", `→ ${S.drift}`, Y.drift);
  for (const y of [Y.unsure - 9, Y.notes - 10, Y.surprise - 18, Y.layers - 8, Y.reach - 10, Y.drift - 14]) {
    o.push(`<line class="grid-faint" x1="0" x2="${W - R}" y1="${y}" y2="${y}"/>`);
  }

  view.forEach((c, i) => {
    const e = c.ctrl.entropy, accent = (c.ctrl.accent ?? 0) > 0, far = (c.ctrl.reach ?? 0) > 0.8;
    let t = c.text.replace(/\n/g, "↵").trim() || "·";
    if (t.length > 7) t = t.slice(0, 6) + "…";
    o.push(`<text class="mono fh${bin(e)}" x="${xc(i)}" y="${Y.tok}" text-anchor="middle" font-size="12.5"`
      + ` font-weight="${accent ? 700 : 500}"${far ? ' text-decoration="underline"' : ""}>${esc(t)}</text>`);
  });

  const bars = (top, get, fill, ref, refLabel) => {
    const base = top + BAR;
    o.push(`<line class="grid" x1="${L}" x2="${W - R}" y1="${base}" y2="${base}"/>`);
    o.push(`<line class="ref" x1="${L}" x2="${W - R}" y1="${base - ref * BAR}" y2="${base - ref * BAR}"/>`);
    o.push(`<text class="tiny" x="${L - 6}" y="${base - ref * BAR + 3}" text-anchor="end">${refLabel}</text>`);
    view.forEach((c, i) => {
      const v = clamp01(get(c)), h = Math.max(1.5, v * BAR), [cls, op] = fill(v);
      o.push(`<rect class="${cls}"${op === undefined ? "" : ` fill-opacity="${op}"`} x="${x(i) + cw * 0.22}"`
        + ` y="${base - h}" width="${cw * 0.56}" height="${h}" rx="1.5"/>`);
    });
  };
  bars(Y.unsure, (c) => c.ctrl.entropy, (v) => [`fh${bin(v)}`], 0.5, "0.5");

  // notes: one row per semitone, the style's tonic named
  const ny = (m) => Y.notes + (hi - Math.max(lo, Math.min(hi, m))) * ROW;
  for (let m = lo; m <= hi; m++) {
    if (((m - tonic) % 12 + 12) % 12) continue;
    o.push(`<line class="grid-faint" x1="${L}" x2="${W - R}" y1="${ny(m)}" y2="${ny(m)}"/>`);
    o.push(`<text class="tiny" x="${L - 6}" y="${ny(m) + 3}" text-anchor="end">${noteName(m)}</text>`);
  }
  view.forEach((c, i) => {
    const p = c.played ?? {}, notes = p.notes ?? [];
    if (!notes.length && !p.recall) return;
    const lmax = Math.max(1e-9, ...notes.map(([, l]) => l));
    let jm = -1;
    notes.forEach(([m, l], j) => { if (m === p.melody && (jm < 0 || l > notes[jm][1])) jm = j; });
    const order = notes.map((_, j) => j).sort((a, b) => notes[a][1] - notes[b][1]);
    for (const j of order) {
      const [m, l] = notes[j];
      if (l < 3e-4) continue; // below -70 dB
      const r = 1.4 + 5.4 * Math.sqrt(l / lmax);
      if (j === jm) o.push(`<circle class="f-chord" cx="${xc(i)}" cy="${ny(m)}" r="${r}"/>`);
      else o.push(`<circle class="f-chord s-chord" fill-opacity="0.18" stroke-opacity="0.75" stroke-width="1" cx="${xc(i)}" cy="${ny(m)}" r="${r}"/>`);
    }
    if (p.recall) {
      o.push(`<circle class="s-echo" fill="none" stroke-width="2" cx="${xc(i)}" cy="${ny(p.recall[0])}" r="6"/>`);
    }
  });
  const ly = Y.surprise - 24;
  o.push(`<circle class="f-chord" cx="${L + 4}" cy="${ly}" r="4"/><text class="tiny" x="${L + 12}" y="${ly + 3}">chosen token</text>`);
  o.push(`<circle class="f-chord s-chord" fill-opacity="0.18" stroke-width="1" cx="${L + 104}" cy="${ly}" r="4"/>`
    + `<text class="tiny" x="${L + 112}" y="${ly + 3}">other guesses · size = loudness</text>`);
  if (style === "ambient") {
    o.push(`<circle class="s-echo" fill="none" stroke-width="2" cx="${L + 334}" cy="${ly}" r="4"/>`
      + `<text class="tiny" x="${L + 342}" y="${ly + 3}">recall: a note replayed from earlier</text>`);
  }

  o.push(`<line class="grid" x1="${L}" x2="${W - R}" y1="${Y.surprise}" y2="${Y.surprise}" stroke-dasharray="2 4"/>`);
  view.forEach((c, i) => {
    const a = clamp01(c.ctrl.accent);
    if (a <= 0) return;
    const s = 5 + 8 * a, cx = xc(i), cy = Y.surprise;
    o.push(`<path class="f-pluck" d="M${cx} ${cy - s} L${cx + s * 0.7} ${cy} L${cx} ${cy + s} L${cx - s * 0.7} ${cy} Z"/>`);
  });

  ["late", "", "", "early"].forEach((name, r) => {
    const b = 3 - r, y = Y.layers + r * DRH;
    if (name) o.push(`<text class="tiny" x="${L - 6}" y="${y + DRH / 2 + 3}" text-anchor="end">${name}</text>`);
    view.forEach((c, i) => o.push(`<rect class="f-drone" fill-opacity="${(0.06 + 0.94 * clamp01(c.ctrl[`band${b}`])).toFixed(2)}"`
      + ` x="${x(i) + 1}" y="${y + 1}" width="${cw - 2}" height="${DRH - 2}" rx="2"/>`));
  });

  bars(Y.reach, (c) => c.ctrl.reach, () => ["f-echo"], 0.5, "0.5");
  const dref = driftRef(style, cfg);
  bars(Y.drift, (c) => c.ctrl.drift, (v) => ["f-drift", v > dref ? 1 : 0.3], dref,
    style === "readout" ? `jump ${dref}` : `${dref}`);
  if (style === "ambient") {
    view.forEach((c, i) => {
      if (c.played?.change && c.played.chord) {
        o.push(`<text class="mono chordname" x="${xc(i)}" y="${Y.drift - 1}" text-anchor="middle">${esc(c.played.chord)}</text>`);
      }
    });
  }

  svg.setAttribute("viewBox", `0 0 ${W} ${TOTAL}`);
  svg.innerHTML = o.join("");
}

// ------------------------------------------------------------- the patch
// Each measurement: what it is, plainly and then exactly (`code` in `how`),
// and the sound it drives in each style.
export const PATCH = [
  { sig: "Unsure", term: "entropy", what: "How spread out its guesses for the next token are.", jack: ["var(--h0)", "var(--h4)"],
    how: "The entropy of the next-token distribution over all 151,936 tokens, `−Σ p ln p`. Near 0 when one token holds nearly all the probability.",
    ambient: ["Off the chord", "Sure notes land on the chord, struck and bright. Unsure ones stray off it and blur into the reverb."],
    readout: ["Timbre", "Sure: a soft, clean tone. Unsure: detuned, bell-like and noisy."] },
  { sig: "Guesses", term: "top 6", what: "Its six likeliest next tokens, and their odds.", jack: "var(--c-chord)",
    how: "The six highest probabilities after the softmax. It always writes the likeliest, so the first is the token it writes.",
    ambient: ["Melody and halo", "The chosen token plays the melody, always on the same step of the scale. The other guesses ring softly above."],
    readout: ["Chord", "One note per guess, louder when likelier. One clear note: one obvious next word."] },
  { sig: "Surprise", term: "surprisal", what: "How unexpected the chosen token was.", jack: "var(--c-pluck)",
    how: "`−ln p` of the token it wrote. That is always its top guess, so this is high only when even the best guess was weak.",
    ambient: ["Chime", "A soft bell above the note."],
    readout: ["Pluck", "A woody pluck, an octave up."] },
  { sig: "Layers", term: "update size", what: "How much each of its 28 layers changed, in four bands.", jack: "var(--c-drone)",
    how: "Each layer adds an update to the token's state, 1,024 numbers (the residual stream). Its size `‖Δh‖`, leaving out 4 dimensions that dwarf the rest, is scored against that layer's typical size, then averaged over layers 1–7, 8–14, 15–21 and 22–28.",
    ambient: ["Pad", "Four voices, early layers lowest. Busy layers swell and brighten."],
    readout: ["Drones", "Four drones, early layers lowest. Busy layers swell and brighten."] },
  { sig: "Reach", term: "attention distance", what: "How far back its attention looks.", jack: "var(--c-echo)",
    how: "For each of a layer's 16 heads, the attention-weighted average of how many tokens back it looks, leaving out the first token (where idle heads park attention). The furthest-looking head per layer, corrected for context length, averaged over layers 15–28.",
    ambient: ["Echo and recall", "More echo. A hard look back replays the note from where it looked."],
    readout: ["Echo", "More echo the further back it looks."] },
  { sig: "Drift", term: "cosine distance", what: "How far its state moved from the last few tokens.", jack: "var(--c-drift)",
    how: "The cosine distance between its state after layer 19 and the running average of earlier tokens' (roughly the last 10). Jumps at a new sentence, topic or language.",
    ambient: ["Chords", "Drift moves the chord on. A switch, like a new language, changes key. A full stop comes home."],
    readout: ["Stereo", "A big move throws the chord to the left or right."] },
];

const code = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>");

export function renderPatch(host, style) {
  host.querySelectorAll(".prow").forEach((r) => r.remove());
  PATCH.forEach((p, i) => {
    const grad = Array.isArray(p.jack), [jl, jr] = grad ? p.jack : [p.jack, p.jack];
    const stroke = grad ? `url(#pg${i})` : p.jack;
    const defs = grad ? `<defs><linearGradient id="pg${i}" x1="0" x2="1" y1="0" y2="0"><stop offset="0" style="stop-color:var(--h0)"/>`
      + `<stop offset="0.5" style="stop-color:var(--h2)"/><stop offset="1" style="stop-color:var(--h4)"/></linearGradient></defs>` : "";
    const [name, desc] = p[style];
    const row = document.createElement("div");
    row.className = "prow";
    row.innerHTML = `<div class="module sig" style="--jack:${jl}"><h3>${p.sig} <span class="term">${esc(p.term)}</span></h3>`
      + `<p>${esc(p.what)}</p><p class="how">${code(p.how)}</p></div>`
      + `<svg class="cable" viewBox="0 0 74 100" preserveAspectRatio="none" aria-hidden="true">${defs}<path d="M0 50 C 30 ${i % 2 ? 78 : 22}, 44 ${i % 2 ? 22 : 78}, 74 50" fill="none" stroke="${stroke}" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`
      + `<div class="module snd" style="--jack:${jr}"><h3>${esc(name)}</h3><p>${esc(desc)}</p></div>`;
    host.append(row);
  });
}

// ------------------------------------------------------------- the taps
// Where in the model each measurement is read, drawn over one real step:
// the pass on " is" (after "The capital of France is") that wrote " Paris"
// (examples/onnx-q8/confident.jsonl, the 8-bit graph the site runs).
const TAP = {
  input: " is",
  delta: [5.7, 3.9, 4.7, 6.2, 6.4, 8.3, 10.3, 12.1, 11.1, 11.4, 13.4, 14.3, 12.9, 12.7, 15.4, 18.8, 22.8, 36.4,
          36.8, 50.2, 62.1, 65.9, 86.9, 85.0, 113.7, 95.1, 111.5, 170.1],
  top: [[" Paris", 0.6766], [" located", 0.0256], [" the", 0.0204], ["...", 0.0153], [" ____", 0.0148], [" ______", 0.0137]],
  entropy: 2.19,
};

export function drawTaps(svg) {
  const S = 150, W = 1100, X = (l) => 92 + l * 19, o = [];
  const jack = (x, y, color) => o.push(`<circle cx="${x}" cy="${y}" r="5" style="fill:var(--panel);stroke:${color};stroke-width:2.5"/>`);
  const callout = (x, y, color, name, detail) => {
    jack(x + 5, y - 4, color);
    o.push(`<text class="lane-name" x="${x + 16}" y="${y}">${esc(name)}</text>`);
    o.push(`<text class="lane-sig" x="${x}" y="${y + 16}">${esc(detail)}</text>`);
  };
  o.push(`<defs><linearGradient id="tapgrad" x1="0" x2="1" y1="0" y2="0"><stop offset="0" style="stop-color:var(--h0)"/>`
    + `<stop offset="0.5" style="stop-color:var(--h2)"/><stop offset="1" style="stop-color:var(--h4)"/></linearGradient></defs>`);

  // The token in, and the residual stream through the 28 layers.
  o.push(`<text class="tiny" x="31" y="${S - 22}" text-anchor="middle">token in</text>`);
  o.push(`<rect x="0" y="${S - 15}" width="62" height="30" rx="6" style="fill:var(--panel);stroke:var(--line)"/>`);
  o.push(`<text class="mono" x="31" y="${S + 4}" text-anchor="middle" font-size="12.5">“${esc(TAP.input)}”</text>`);
  o.push(`<line x1="62" x2="700" y1="${S}" y2="${S}" style="stroke:var(--ink);stroke-width:2"/>`);
  o.push(`<path d="M700 ${S - 5} L710 ${S} L700 ${S + 5} Z" class="f-ink"/>`);
  o.push(`<text class="tiny" x="666" y="${S - 8}" text-anchor="middle">softmax</text>`);

  // Layers: one bar per layer (its update size, log scale), bands below.
  const lo = Math.log(Math.min(...TAP.delta)), hi = Math.log(Math.max(...TAP.delta));
  TAP.delta.forEach((d, l) => {
    const h = 10 + 62 * (Math.log(d) - lo) / (hi - lo), band = Math.floor(l / 7);
    o.push(`<rect class="f-drone" fill-opacity="${0.5 + 0.15 * band}" x="${X(l) + 3}" y="${S - 3 - h}" width="13" height="${h}" rx="1.5"/>`);
  });
  o.push(`<text class="tiny" x="${X(0)}" y="${S - 46}">a bar per layer: its update size (log scale)</text>`);
  for (let b = 0; b < 4; b++) {
    const x0 = X(7 * b) + 3, x1 = X(7 * b + 7) - 3;
    o.push(`<path d="M${x0} ${S + 7} v5 H${x1} v-5" fill="none" style="stroke:var(--c-drone);stroke-width:1.5"/>`);
    o.push(`<text class="tiny" x="${(x0 + x1) / 2}" y="${S + 26}" text-anchor="middle">${7 * b + 1}–${7 * b + 7}</text>`);
  }
  callout(X(0), S + 56, "var(--c-drone)", "Layers", "each layer's update size, in 4 bands");

  // Reach: attention in layers 15-28.
  const r0 = X(14) + 3, r1 = X(28) - 3;
  o.push(`<path d="M${r0} ${S - 82} v-6 H${r1} v6" fill="none" style="stroke:var(--c-echo);stroke-width:1.5"/>`);
  callout(r0, S - 116, "var(--c-echo)", "Reach", "the furthest-looking of 16 heads, layers 15–28");

  // Drift: the state after layer 19.
  const xd = X(19);
  o.push(`<line x1="${xd}" x2="${xd}" y1="${S + 6}" y2="${S + 44}" class="ref"/>`);
  jack(xd, S, "var(--c-drift)");
  callout(xd - 5, S + 56, "var(--c-drift)", "Drift", "state after layer 19 vs. recent tokens");

  // The next-token distribution: its top 6, entropy and surprisal.
  const x0 = 736, bw = 300;
  callout(x0, S - 116, "var(--c-chord)", "Guesses", "the 6 likeliest of 151,936");
  TAP.top.forEach(([t, p], k) => {
    const y = S - 80 + 15 * k;
    o.push(`<text class="mono" x="${x0 + 70}" y="${y + 4}" text-anchor="end" font-size="11">“${esc(t)}”</text>`);
    o.push(`<rect class="f-chord" fill-opacity="${k ? 0.45 : 1}" x="${x0 + 76}" y="${y - 4}" width="${Math.max(1.5, p * bw)}" height="9" rx="1.5"/>`);
    o.push(`<text class="tiny" x="${x0 + 82 + Math.max(1.5, p * bw)}" y="${y + 4}">${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%</text>`);
  });
  const p = TAP.top[0][1];
  callout(x0, S + 56, "url(#tapgrad)", "Unsure", `entropy of all of them: ${TAP.entropy.toFixed(2)} nats`);
  callout(x0, S + 96, "var(--c-pluck)", "Surprise", `−ln p of the token it wrote: −ln ${p.toFixed(2)} = ${(-Math.log(p)).toFixed(2)}`);

  svg.setAttribute("viewBox", `0 0 ${W} ${S + 120}`);
  svg.innerHTML = o.join("");
}

// ------------------------------------------------------------ the clocks
// nTok tokens, written at writeRate, heard at the style's pace after its
// prompt sweep, then the tail (rests after punctuation left out).
export function drawClock(svg, cfg, nTok, { writeRate = 20 } = {}) {
  const pb = cfg.playback, rate = playbackRate(cfg);
  const start = pb.sweep_s + (pb.sweep_gap_s ?? 0.5), end = start + nTok / rate, tail = pb.tail_s;
  const span = end + tail;
  const step = span <= 24 ? 2 : span <= 60 ? 5 : span <= 120 ? 10 : 20;
  const T = Math.ceil(span / step) * step;
  const W = 1100, L = 168, R = 18, X = (s) => L + s * (W - L - R) / T;
  const gen = (i) => 0.15 + i / writeRate;
  const o = [];
  for (let s = 0; s <= T; s += step) {
    o.push(`<line class="grid-faint" x1="${X(s)}" x2="${X(s)}" y1="10" y2="128"/>`);
    o.push(`<text class="tiny" x="${X(s)}" y="144" text-anchor="middle">${s} s</text>`);
  }
  const lanes = [{ y: 34, a: "The model writes", b: `~${writeRate} tokens/s, into a queue` },
                 { y: 98, a: "You hear", b: `${rate} tokens/s, then the tail` }];
  for (const l of lanes) {
    o.push(`<text class="lane-name" x="0" y="${l.y + 2}">${l.a}</text>`);
    o.push(`<text class="lane-sig" x="0" y="${l.y + 18}">${esc(l.b)}</text>`);
    o.push(`<line class="grid" x1="${L}" x2="${W - R}" y1="${l.y + 10}" y2="${l.y + 10}"/>`);
  }
  const tick = (s, y, cls, h = 16, op = 1) =>
    o.push(`<rect class="${cls}" fill-opacity="${op}" x="${X(s) - 0.8}" y="${y + 10 - h}" width="1.6" height="${h}"/>`);
  const marks = [...new Set([0, Math.floor(nTok / 2), nTok - 1])];
  for (const i of marks) {
    const s0 = gen(i), s1 = start + i / rate;
    o.push(`<path d="M${X(s0)} ${lanes[0].y + 12} C ${X(s0)} 66, ${X(s1)} 62, ${X(s1)} ${lanes[1].y - 8}" fill="none" class="ref"/>`);
    o.push(`<text class="tiny" x="${X(s1) + 4}" y="${lanes[1].y - 10}">#${i + 1}</text>`);
  }
  for (let i = 0; i < nTok; i++) tick(gen(i), lanes[0].y, "f-ink", 16, 0.85);
  o.push(`<text class="tiny" x="${X(gen(nTok - 1)) + 8}" y="${lanes[0].y + 6}">${nTok} tokens in ~${Math.max(1, Math.round(nTok / writeRate))} s</text>`);
  const y2 = lanes[1].y;
  o.push(`<rect class="f-muted" fill-opacity="0.14" x="${X(0)}" y="${y2 - 12}" width="${X(pb.sweep_s) - X(0)}" height="22" rx="3"/>`);
  o.push(`<text class="tiny" x="${X(pb.sweep_s / 2)}" y="${y2 + 24}" text-anchor="middle">your text, quietly</text>`);
  for (let i = 0; i < nTok; i++) tick(start + i / rate, y2, "f-chord", 16, 1);
  o.push(`<rect class="f-echo" fill-opacity="0.25" x="${X(end)}" y="${y2 - 6}" width="${X(end + tail) - X(end)}" height="16" rx="3"/>`);
  o.push(`<text class="tiny" x="${X(end + tail / 2)}" y="${y2 + 24}" text-anchor="middle">tail</text>`);
  svg.setAttribute("viewBox", `0 0 ${W} 152`);
  svg.innerHTML = o.join("");
}
