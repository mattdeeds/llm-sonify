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
// Live mode (sonify/live.py, Live.play): records arrive as they are
// generated and get their time here, from the player's own clock:
//   {type: "prompt"}                a prompt was sent (its clock starts now)
//   {type: "header", nPrompt}       its prompt records: prompt tokens - 2, at least 1
//   {type: "rec", rec, ctrl}        the next record -> {type: "scheduled", i, tPlay}
//   {type: "end"}                   generation ended: release after the last token
//   {type: "halt"}                  stop: drop what is queued, release now (the echo rings)
//   {type: "dispose"}               stop rendering (the node can then be dropped)
// Idle and asleep: a fresh engine already plays its bed (the ambient pad,
// the readout drones) before any token, as an offline render starts. Live,
// that would sound from the moment the page makes the engine. So the
// processor renders nothing (and its clock stands still) until a "start"
// or "prompt" wakes it, fades in over 0.15 s as live.py's stream does, and
// after a final release plus the style's tail_s (the reverb has decayed by
// then) fades out over 1 s and goes back to sleep, which also stops the
// audio thread's work between answers. Constructed with a schedule (the
// offline checks), it renders from the first quantum at unity gain and
// never sleeps.
//
// Messages out: {type: "ready"}, {type: "started", base},
//   {type: "played", i, t, ctxTime, played} when a token sounds,
//   {type: "released", t, ctxTime, final}. ctxTime: the AudioContext time its block starts.
import { Player } from "./player.js";
import { ArrayNoise } from "./dsp.js";
import { playbackRate } from "./features.js";
import { restTokens } from "./phrasing.js";

class SonifyProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const { bundle, style, controls, schedule = [], noise = null } = options.processorOptions;
    const cfg = bundle.styles[style];
    this.cfg = cfg;
    this.player = new Player(cfg, bundle.bands.length, controls, bundle, noise ? { noise: new ArrayNoise(noise) } : {});
    this.player.eng.warm();
    this.ctxTime = 0.0; // AudioContext time of the block being rendered
    this.player.onEvent = (kind, p) => {
      const t = this.player.t, ctxTime = this.ctxTime;
      if (kind === "token") this.port.postMessage({ type: "played", i: p[0].i, t, ctxTime, played: p[2] });
      else if (kind === "release") this.port.postMessage({ type: "released", t, ctxTime, final: p });
    };
    this.live = null;
    this.alive = true;
    this.base = 0.0;
    this.left = this.right = null;
    this.pos = this.player.N;
    // Output gain, its target and per-sample step; asleep = not rendering.
    const offline = schedule.length > 0;
    this.asleep = !offline;
    this.autoSleep = !offline;
    this.gain = this.gainTarget = offline ? 1.0 : 0.0;
    this.gainStep = 0.0;
    this.sleepAt = null; // player time: fade out from here (a final release + tail_s)
    this.player.onEvent = ((onEvent) => (kind, p) => {
      if (kind === "release" && p && this.autoSleep) this.sleepAt = this.player.t + cfg.playback.tail_s;
      onEvent(kind, p);
    })(this.player.onEvent);
    this.port.onmessage = (e) => this.onMessage(e.data);
    for (const m of schedule) this.onMessage(m);
    this.port.postMessage({ type: "ready" });
  }

  wake() {
    this.sleepAt = null;
    this.asleep = false;
    if (this.gainTarget !== 1.0) {
      this.gainTarget = 1.0;
      this.gainStep = 1.0 / (0.15 * sampleRate);
    }
  }

  onMessage(m) {
    const pl = this.player;
    switch (m.type) {
      case "start":
        this.wake();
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
      case "prompt":
        this.wake();
        this.live = { tSent: pl.t, nPrompt: 1, slot: null, last: null, firstGen: true, firstPhase: null,
                      releaseAt: null, stopped: false };
        break;
      case "header":
        if (this.live) this.live.nPrompt = m.nPrompt;
        break;
      case "rec":
        this.liveRec(m.rec, m.ctrl);
        break;
      case "end":
        this.liveEnd();
        break;
      case "halt":
        this.liveHalt();
        break;
      case "dispose":
        this.alive = false;
        break;
    }
  }

  // One record, as Live.play's handle() schedules it (clock pace).
  liveRec(rec, ctrl) {
    const lv = this.live, pl = this.player, pc = this.cfg.playback;
    if (!lv) return;
    lv.firstPhase ??= rec.phase;
    const sweep = pc.prompt === "sweep";
    if (lv.stopped || (rec.phase === "prompt" && !sweep)) return;
    const lead = this.cfg.live.lead_ms / 1000.0, now = pl.t + lead;
    let at;
    if (rec.phase === "prompt") {
      at = Math.max(lv.slot ?? now, now);
      lv.slot = at + pc.sweep_s / lv.nPrompt;
    } else {
      if (lv.firstGen && lv.slot !== null && sweep && lv.firstPhase === "prompt") lv.slot += pc.sweep_gap_s;
      at = Math.max(lv.slot ?? now, now);
      lv.slot = at + (1.0 + restTokens(rec.text, pc)) / playbackRate(this.cfg);
      lv.firstGen = false;
    }
    if (lv.last === null) pl.resume(at);
    pl.token(at, rec, ctrl);
    lv.last = at;
    this.port.postMessage({ type: "scheduled", i: rec.i, tPlay: at - lv.tSent });
  }

  liveEnd() {
    const lv = this.live, pl = this.player;
    if (!lv || lv.releaseAt !== null) return;
    const lead = this.cfg.live.lead_ms / 1000.0;
    lv.releaseAt = lv.last !== null ? lv.last + 1.0 / playbackRate(this.cfg) : pl.t + lead;
    pl.release(lv.releaseAt, true);
    this.port.postMessage({ type: "releasing", release: lv.releaseAt - lv.tSent });
  }

  liveHalt() {
    const lv = this.live, pl = this.player;
    if (!lv || lv.stopped) return;
    lv.stopped = true;
    lv.releaseAt = pl.t + this.cfg.live.lead_ms / 1000.0;
    pl.stop(lv.releaseAt);
    pl.release(lv.releaseAt, true);
    this.port.postMessage({ type: "releasing", release: lv.releaseAt - lv.tSent, halted: true });
  }

  process(inputs, outputs) {
    const out = outputs[0], L = out[0], R = out[1] ?? out[0], N = this.player.N;
    if (!this.alive) return false;
    if (this.asleep) return true; // the outputs are zeros
    for (let i = 0; i < L.length; i++) {
      if (this.pos >= N) {
        this.ctxTime = currentTime + i / sampleRate;
        [this.left, this.right] = this.player.block();
        this.pos = 0;
        if (this.sleepAt !== null && this.player.t >= this.sleepAt && this.gainTarget !== 0.0) {
          this.gainTarget = 0.0;
          this.gainStep = 1.0 / (1.0 * sampleRate);
        }
      }
      if (this.gain !== this.gainTarget) {
        this.gain = this.gain < this.gainTarget ? Math.min(this.gainTarget, this.gain + this.gainStep)
          : Math.max(this.gainTarget, this.gain - this.gainStep);
        if (this.gain === 0.0) { // faded out: sleep until the next prompt (the rest of this quantum is zeros)
          this.asleep = true;
          this.sleepAt = null;
          return true;
        }
      }
      L[i] = this.left[this.pos] * this.gain;
      R[i] = this.right[this.pos] * this.gain;
      this.pos++;
    }
    return true;
  }
}

registerProcessor("sonify", SonifyProcessor);
