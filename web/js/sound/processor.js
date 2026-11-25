// AudioWorklet: the Player (engine + schedule) on the audio thread.
// Renders the engine's 256-sample blocks and hands them out 128 frames at a
// time. Load with audioWorklet.addModule("js/sound/processor.js"), then
//   new AudioWorkletNode(ctx, "sonify", {outputChannelCount: [2], processorOptions:
//     {bundle, style, controls, schedule?, noise?}})
//
// Messages in (times in seconds on the player's clock, which starts at 0
// with the first rendered block; "start" sets an offset for later events):
//   {type: "start", lead}           later events' `at` count from now + lead
//   {type: "token", at, rec, ctrl}  rec: a trace record; ctrl: its normalized controls
//   {type: "release", at, final}    {type: "resume", at}    {type: "stop", at}
// Messages out: {type: "ready"}, {type: "started", base},
//   {type: "played", i, t, played} when a token sounds, {type: "released", t}.
import { Player } from "./player.js";
import { ArrayNoise } from "./dsp.js";

class SonifyProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const { bundle, style, controls, schedule = [], noise = null } = options.processorOptions;
    const cfg = bundle.styles[style];
    this.player = new Player(cfg, bundle.bands.length, controls, bundle, noise ? { noise: new ArrayNoise(noise) } : {});
    this.player.eng.warm();
    this.player.onEvent = (kind, p) => {
      if (kind === "token") this.port.postMessage({ type: "played", i: p[0].i, t: this.player.t, played: p[2] });
      else if (kind === "release") this.port.postMessage({ type: "released", t: this.player.t });
    };
    this.base = 0.0;
    this.left = this.right = null;
    this.pos = this.player.N;
    this.port.onmessage = (e) => this.onMessage(e.data);
    for (const m of schedule) this.onMessage(m);
    this.port.postMessage({ type: "ready" });
  }

  onMessage(m) {
    const pl = this.player;
    switch (m.type) {
      case "start":
        this.base = pl.t + (m.lead ?? 0.1);
        this.port.postMessage({ type: "started", base: this.base });
        break;
      case "token":
        pl.token(this.base + m.at, m.rec, m.ctrl);
        break;
      case "release":
        pl.release(this.base + m.at, m.final ?? true);
        break;
      case "resume":
        pl.resume(this.base + m.at);
        break;
      case "stop":
        pl.stop(this.base + m.at);
        break;
    }
  }

  process(inputs, outputs) {
    const out = outputs[0], L = out[0], R = out[1] ?? out[0], N = this.player.N;
    for (let i = 0; i < L.length; i++) {
      if (this.pos >= N) {
        [this.left, this.right] = this.player.block();
        this.pos = 0;
      }
      L[i] = this.left[this.pos];
      R[i] = this.right[this.pos];
      this.pos++;
    }
    return true;
  }
}

registerProcessor("sonify", SonifyProcessor);
