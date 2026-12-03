// The sound's settings, editable on the page: per style, a few settings of
// each mapping (the patch's order), each a path into the style's config
// (mapping.toml, ambient.toml as the site bundle carries them). Edits live
// in this tab only: tunedCfg applies them to a copy of the defaults, and the
// site builds the style's engine again from that copy at the next Play.
import { PATCH } from "./score.js";

const NOTE = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const noteName = (m) => NOTE[((m % 12) + 12) % 12] + (Math.floor(m / 12) - 1);
const MODES = ["ionian", "dorian", "phrygian", "lydian", "mixolydian", "aeolian"];

// [path, label, min, max, step, fmt?] or [path, label, {options}] for a select.
const r = (path, label, min, max, step, fmt) => ({ path, label, min, max, step, fmt });
const sel = (path, label, options) => ({ path, label, options });

export const TUNE = {
  ambient: [
    { sig: "Unsure", jack: "grad", params: [
      r("ambient.harmony.snap_below", "Snaps to the chord below", 0, 1, 0.05),
      r("ambient.melody.attack_ms", "Attack when sure (ms)", 1, 60, 1),
      r("ambient.melody.blur_attack_ms", "Attack when unsure (ms)", 5, 400, 5),
      r("ambient.blur.reverb_send", "Extra reverb when unsure", 0, 1, 0.05),
    ] },
    { sig: "Guesses", jack: "var(--c-chord)", params: [
      sel("ambient.key.tonic", "Key", Array.from({ length: 12 }, (_, i) => [48 + i, NOTE[i]])),
      sel("ambient.key.mode", "Mode", MODES.map((m) => [m, m])),
      r("ambient.melody.gain_db", "Melody level (dB)", -30, 0, 1),
      r("ambient.halo.gain_db", "Halo level (dB)", -40, -6, 1),
      r("ambient.halo.prob_gamma", "Halo note level: p to the power", 0.25, 2, 0.05),
    ] },
    { sig: "Surprise", jack: "var(--c-pluck)", params: [
      r("features.accent_threshold", "Chimes above", 0.5, 0.99, 0.01),
      r("ambient.chime.gain_db", "Chime level (dB)", -40, -6, 1),
    ] },
    { sig: "Layers", jack: "var(--c-drone)", params: [
      r("ambient.pad.gain_db", "Pad level (dB)", -45, -12, 1),
      r("ambient.pad.floor", "Level when quiet (share of full)", 0, 1, 0.05),
      r("ambient.pad.bright_max", "Brightest (harmonics)", 1, 10, 0.5),
    ] },
    { sig: "Reach", jack: "var(--c-echo)", params: [
      r("ambient.echo.send_min", "Echo at reach 0", 0, 1, 0.02),
      r("ambient.echo.send_max", "Echo at reach 1", 0, 1, 0.02),
      r("ambient.echo.feedback_max", "Most feedback", 0, 0.9, 0.05),
      r("ambient.recall.threshold", "Recall above", 0.5, 0.99, 0.01),
      r("ambient.recall.min_back", "Recall from at least (tokens back)", 1, 64, 1),
    ] },
    { sig: "Drift", jack: "var(--c-drift)", params: [
      r("ambient.harmony.drift_floor", "Drift counts above", 0, 1, 0.05),
      r("ambient.harmony.change_at", "Chord moves at a total of", 0.25, 5, 0.25),
      r("ambient.harmony.min_hold_s", "Shortest chord (s)", 0, 16, 0.5),
      r("ambient.harmony.key_drift", "Key changes above", 0.9, 1, 0.005),
    ] },
  ],
  readout: [
    { sig: "Unsure", jack: "grad", params: [
      r("timbre.fm_clean_index", "FM index when sure", 0, 3, 0.1),
      r("timbre.fm_noisy_index", "FM index when unsure", 0, 5, 0.1),
      r("timbre.detune_cents", "Detune when unsure (cents)", 0, 100, 1),
      r("timbre.noise_gain_db", "Noise when unsure (dB)", -60, -6, 1),
    ] },
    { sig: "Guesses", jack: "var(--c-chord)", params: [
      r("chord.base_note", "Lowest note", 36, 72, 1, noteName),
      r("chord.octaves", "Octaves", 1, 4, 1),
      r("chord.gain_db", "Chord level (dB)", -30, 0, 1),
      r("chord.prob_gamma", "Note level: p to the power", 0.25, 2, 0.05),
      r("chord.chosen_boost", "Chosen note louder by (×)", 1, 4, 0.1),
    ] },
    { sig: "Surprise", jack: "var(--c-pluck)", params: [
      r("features.accent_threshold", "Plucks above", 0.5, 0.99, 0.01),
      r("accent.gain_db", "Pluck level (dB)", -30, 0, 1),
    ] },
    { sig: "Layers", jack: "var(--c-drone)", params: [
      r("drones.gain_db", "Drone level (dB)", -45, -6, 1),
      r("drones.floor", "Level when quiet (share of full)", 0, 1, 0.05),
      r("drones.bright_max", "Brightest (harmonics)", 1, 12, 0.5),
    ] },
    { sig: "Reach", jack: "var(--c-echo)", params: [
      r("echo.delay_min_ms", "Shortest delay (ms)", 20, 1500, 10),
      r("echo.delay_max_ms", "Longest delay (ms)", 20, 1500, 10),
      r("echo.feedback_max", "Most feedback", 0, 0.9, 0.01),
      r("echo.send_max", "Echo at reach 1", 0, 1, 0.02),
    ] },
    { sig: "Drift", jack: "var(--c-drift)", params: [
      r("drift.pan_threshold", "Jumps aside above", 0, 1, 0.05),
      r("drift.pan_width", "How far aside (0 to 1)", 0, 1, 0.05),
      r("drones.drift_cents", "Drone beating at drift 1 (cents)", 0, 100, 1),
    ] },
  ],
};

const get = (cfg, path) => path.split(".").reduce((o, k) => o?.[k], cfg);
function set(cfg, path, v) {
  const ks = path.split("."), last = ks.pop();
  ks.reduce((o, k) => o[k], cfg)[last] = v;
}

// The style's config with the edits applied (the defaults if there are none).
export function tunedCfg(cfg, edits) {
  if (!edits || !Object.keys(edits).length) return cfg;
  const out = structuredClone(cfg);
  for (const [path, v] of Object.entries(edits)) set(out, path, v);
  // The delay line is sized for the longest delay: keep it the longer one.
  out.echo.delay_max_ms = Math.max(out.echo.delay_max_ms, out.echo.delay_min_ms);
  return out;
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const decimals = (step) => (String(step).split(".")[1] ?? "").length;
const show = (p, v) => (p.fmt ? p.fmt(v) : Number(v).toFixed(decimals(p.step)));

// The settings for one style into host. defaults: the style's config as
// shipped; edits: {path: value}, changed in place; onChange() after each edit.
export function renderTune(host, style, defaults, edits, onChange) {
  host.replaceChildren();
  for (const g of TUNE[style]) {
    const card = document.createElement("div");
    card.className = "tune-card";
    card.style.setProperty("--jack", g.jack === "grad" ? "linear-gradient(90deg, var(--h0), var(--h2), var(--h4))" : g.jack);
    const snd = PATCH.find((x) => x.sig === g.sig)?.[style]?.[0] ?? "";
    card.innerHTML = `<h3>${esc(g.sig)} <span>${esc(snd)}</span></h3>`;
    for (const p of g.params) {
      const def = get(defaults, p.path), id = `tune-${style}-${p.path.replace(/\./g, "-")}`;
      const row = document.createElement("div");
      row.className = "tune-row";
      const input = p.options
        ? `<select id="${id}">${p.options.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("")}</select>`
        : `<input type="range" id="${id}" min="${p.min}" max="${p.max}" step="${p.step}">`;
      row.innerHTML = `<label for="${id}">${esc(p.label)}</label>${input}`
        + `<output for="${id}"></output><button type="button" class="tune-reset" title="Back to the default">reset</button>`;
      const el = row.querySelector(p.options ? "select" : "input"), out = row.querySelector("output");
      const btn = row.querySelector(".tune-reset");
      const parse = (s) => (typeof def !== "number" ? s : p.options ? Number(s) : Number(Number(s).toFixed(decimals(p.step))));
      const sync = () => {
        const v = p.path in edits ? edits[p.path] : def;
        el.value = String(v);
        out.textContent = p.options ? "" : show(p, v);
        const changed = p.path in edits;
        row.classList.toggle("changed", changed);
        btn.hidden = !changed;
        btn.setAttribute("aria-label", `Reset ${p.label} to ${p.options ? def : show(p, def)}`);
      };
      el.addEventListener(p.options ? "change" : "input", () => {
        const v = parse(el.value);
        if (v === def) delete edits[p.path];
        else edits[p.path] = v;
        sync();
        onChange();
      });
      btn.onclick = () => {
        delete edits[p.path];
        sync();
        onChange();
      };
      sync();
      card.append(row);
    }
    host.append(card);
  }
}
