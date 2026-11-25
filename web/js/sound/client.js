// Main-thread side of the sound: normalizes records, schedules them on the
// AudioWorklet (processor.js) and plays.
import { Normalizer, playbackRate, tokenOnsets } from "./features.js";

export async function loadBundle(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

// The control names the Player smooths (every Normalizer output; accent is per token).
export const controlNames = (bundle) => [...Object.keys(bundle.calibration.ref), "accent"];

// What synth.render_trace schedules for a whole trace, as worklet messages
// (times from 0): each token at its onset, then the final release.
export function traceSchedule(trace, cfg, bundle, mode = "clock") {
  const recs = trace.records;
  const norm = new Normalizer(bundle.calibration, cfg, trace.header.n_layers, bundle.bands);
  const onsets = tokenOnsets(recs, cfg, mode);
  const order = recs.map((_, i) => i).filter((i) => Number.isFinite(onsets[i]));
  order.sort((a, b) => onsets[a] - onsets[b] || a - b);
  const events = order.map((i) => ({ type: "token", at: onsets[i], rec: recs[i], ctrl: norm.controls(recs[i]) }));
  let endNotes = Math.max(...order.map((i) => onsets[i])) + 1.0 / playbackRate(cfg);
  if (mode === "played") endNotes = trace.end?.play?.release ?? endNotes;
  events.push({ type: "release", at: endNotes, final: true });
  return { events, controls: controlNames(bundle), endNotes, seconds: endNotes + cfg.playback.tail_s };
}

export class SoundOut {
  // A running AudioContext with the sonify worklet for one style.
  static async create(bundle, style, { ctx = null, onPlayed = null } = {}) {
    const cfg = bundle.styles[style];
    ctx = ctx ?? new AudioContext({ sampleRate: cfg.synth.sample_rate, latencyHint: "playback" });
    await ctx.audioWorklet.addModule(new URL("./processor.js", import.meta.url));
    const node = new AudioWorkletNode(ctx, "sonify", {
      numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2],
      processorOptions: { bundle, style, controls: controlNames(bundle) },
    });
    const out = new SoundOut(ctx, node, bundle, style);
    out.onPlayed = onPlayed;
    await new Promise((resolve) => {
      node.port.onmessage = (e) => {
        if (e.data.type === "ready") resolve();
        else if (e.data.type === "played") out.onPlayed?.(e.data);
      };
    });
    node.connect(ctx.destination);
    return out;
  }

  constructor(ctx, node, bundle, style) {
    this.ctx = ctx;
    this.node = node;
    this.bundle = bundle;
    this.style = style;
    this.cfg = bundle.styles[style];
  }

  // Play a whole trace as render_trace would (clock pace), starting ~lead s from now.
  playTrace(trace, { lead = 0.15, mode = "clock" } = {}) {
    const s = traceSchedule(trace, this.cfg, this.bundle, mode);
    this.node.port.postMessage({ type: "start", lead });
    for (const m of s.events) this.node.port.postMessage(m);
    return s;
  }

  async close() {
    this.node.disconnect();
    await this.ctx.close();
  }
}
