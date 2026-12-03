// MIDI out (Web MIDI: Chrome, Edge, Firefox): the notes the sound engine
// plays, sent to a MIDI port, each stamped with the performance.now() time
// its sound is heard, so a synth on the port plays in step with the page.
//
// Channels (split): 1 the melody (the chosen token's note), 2 the other
// guesses (ambient's halo, the rest of the readout's chord), 3 surprise
// (chime or pluck), 4 recall (ambient), 5 the pad's four voices (ambient).
// With split off, all of it on channel 1. Each token also sends, on channel
// 1: CC1 unsure, CC16-19 the four layer bands (early to late), CC20 drift,
// CC91 reach (all 0-127 from the 0-1 controls).
//
// Note lengths: an ambient word note rings until the next one, a light note
// for its hold, the pad until its chord changes; everything else ends just
// before the next token could start (0.95 of a token at the style's pace).

const dB = (x) => 20 * Math.log10(Math.max(x, 1e-9));
// A synth level (linear) -> velocity: lo..hi dB onto vlo..vhi.
const vel = (level, lo, hi, vlo, vhi) =>
  Math.round(Math.max(1, Math.min(127, vlo + (dB(level) - lo) / (hi - lo) * (vhi - vlo))));
const cc = (v) => Math.round(Math.max(0, Math.min(1, v ?? 0)) * 127);
const key = (n) => Math.max(0, Math.min(127, Math.round(n)));

export class MidiOut {
  static get supported() {
    return typeof navigator !== "undefined" && typeof navigator.requestMIDIAccess === "function";
  }

  constructor() {
    this.access = null;
    this.port = null;
    this.split = true;
    this.legato = true;   // ambient: word notes ring until the next one
    this.held = new Set(); // channel << 7 | note, for notes held until an event
    this.melody = null;
    this.pad = [];
  }

  async connect() {
    this.access ??= await navigator.requestMIDIAccess();
    return this.ports();
  }

  ports() {
    return this.access ? [...this.access.outputs.values()].map((p) => ({ id: p.id, name: p.name })) : [];
  }

  use(id) {
    this.panic();
    this.port = (id && this.access?.outputs.get(id)) || null;
  }

  ch(n) { return this.split ? n : 0; }

  send(bytes, at) {
    if (!this.port) return;
    try {
      this.port.send(bytes, at);
    } catch (e) {
      console.warn("MIDI send failed", e);
    }
  }

  // A note held until noteOff (ends a held copy of itself first).
  on(ch, note, v, at) {
    const k = (ch << 7) | key(note);
    if (this.held.has(k)) this.send([0x80 | ch, k & 127, 0], at);
    this.held.add(k);
    this.send([0x90 | ch, k & 127, v], at);
    return k;
  }

  off(k, at) {
    if (k === null || !this.held.has(k)) return;
    this.held.delete(k);
    this.send([0x80 | (k >> 7), k & 127, 0], at);
  }

  // A note of known length: both messages now, the off one stamped ahead.
  note(ch, note, v, at, ms) {
    this.send([0x90 | ch, key(note), v], at);
    this.send([0x80 | ch, key(note), 0], at + ms);
  }

  // One token, as the engine played it: played (its notes), ctrl (the
  // controls), at (performance.now() ms when it is heard), rate (tokens/s).
  token(played, ctrl, at, rate) {
    if (!this.port || !played) return;
    const step = 950 / rate, c1 = this.ch(0);
    const ccs = [[1, ctrl.entropy], [16, ctrl.band0], [17, ctrl.band1], [18, ctrl.band2], [19, ctrl.band3],
                 [20, ctrl.drift], [91, ctrl.reach]];
    for (const [n, v] of ccs) this.send([0xb0 | c1, n, cc(v)], at);

    const notes = played.notes ?? [];
    let jm = -1; // the chosen note: the loudest entry at the melody's pitch
    notes.forEach(([n, l], j) => { if (n === played.melody && (jm < 0 || l > notes[jm][1])) jm = j; });
    notes.forEach(([n, l], j) => {
      if (j !== jm && dB(l) > -60) this.note(this.ch(1), n, vel(l, -60, -20, 8, 100), at, step);
    });
    if (jm >= 0) {
      const [n, l] = notes[jm], v = vel(l, -24, -10, 40, 120);
      if (!this.legato) this.note(c1, n, v, at, step);
      else if (played.hold != null) this.note(c1, n, v, at, played.hold * 1000);
      else {
        this.off(this.melody, at);
        this.melody = this.on(c1, n, v, at);
      }
    }
    if (played.accent) {
      const [n, a] = played.accent;
      this.note(this.ch(2), n, Math.round(40 + 87 * Math.min(1, a)), at, 300);
    }
    if (played.recall) {
      const [n, l, , delay] = played.recall;
      this.note(this.ch(3), n, vel(l, -42, -17, 30, 100), at + delay * 1000, step);
    }
    if (played.pad) this.setPad(played.pad, at);
  }

  setPad(notes, at) {
    const c = this.ch(4);
    notes.forEach((n, b) => {
      const k = (c << 7) | key(n);
      if (this.pad[b] === k) return;
      this.off(this.pad[b] ?? null, at);
      this.pad[b] = this.on(c, n, 64, at);
    });
  }

  // The answer's final release: end the held notes then.
  release(at) {
    this.off(this.melody, at);
    this.melody = null;
    for (const k of this.pad) this.off(k ?? null, at);
    this.pad = [];
  }

  // Everything off now (a new port, a new channel layout, leaving the page).
  panic() {
    if (!this.port) return;
    this.port.clear?.();
    for (const k of this.held) this.send([0x80 | (k >> 7), k & 127, 0]);
    for (let c = 0; c < 5; c++) this.send([0xb0 | c, 123, 0]);
    this.held.clear();
    this.melody = null;
    this.pad = [];
  }
}
