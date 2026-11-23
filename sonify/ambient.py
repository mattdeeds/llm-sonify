"""Ambient style: the same signals as the readout engine, in a musical
vocabulary. Same interface as synth.Engine (token / release / resume /
process), so the Player, live mode, OSC, render and plots work unchanged.

Phase 1 (docs/plan.md, "Ambient style"): melody, timbre and a synced echo
over one held chord.

- melody: the chosen token. Its pitch class is a hash into a 7-note mode, so
          a token always gets the same scale degree; the octave is the one
          nearest the previous note inside [ambient.melody] range, so the line
          never moves more than a tritone. A soft FM electric-piano voice,
          harmonic partials only, that rings and decays (no note-off).
          Entropy blurs it: unsure notes get a softer attack, less
          brightness, less dry level and more reverb.
- chime:  a surprisal accent is a harmonic bell an octave above the note.
- pad:    one voice per layer band, each a tone of the held chord (root,
          fifth, third, colour tone); a band's activity sets its level and
          brightness. Slow smoothing makes it swell and settle.
- echo:   ping-pong delay at a fixed time synced to the token clock (no
          pitch glide); reach sets send and feedback. A long FDN reverb.
"""
from __future__ import annotations

import math

import numpy as np

from .synth import TWO_PI, Drones, FDNReverb, Limiter, PingPong, _mix32, _pan_gains, db, midi_hz

MODES = {
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
}


class Key:
    """A tonic (MIDI note) and a 7-note mode. Degrees count from the tonic
    and may run past 6 or below 0 into other octaves."""

    def __init__(self, tonic: int, mode: str):
        if mode not in MODES:
            raise ValueError(f"[ambient.key].mode must be one of {sorted(MODES)}, not {mode!r}")
        self.tonic, self.mode, self.steps = int(tonic), mode, MODES[mode]

    def note(self, degree: int) -> int:
        octv, step = divmod(int(degree), 7)
        return self.tonic + 12 * octv + self.steps[step]

    def pitch_class(self, degree: int) -> int:
        return self.note(degree) % 12


def token_degree(token_id: int) -> int:
    """A token's scale degree, 0-6: a fixed hash, independent of the readout's."""
    return _mix32(int(token_id) ^ 0x2C1B3C6D) % 7


def voice_lead(pc: int, prev: float, lo: int, hi: int, center: float, pull: float) -> int:
    """The note of pitch class `pc` in [lo, hi] nearest `prev`, with a gentle
    pull toward `center` so the line doesn't park at an edge of the range."""
    cands = [n for n in range(lo, hi + 1) if n % 12 == pc]
    if not cands:
        raise ValueError(f"melody range {lo}-{hi} holds no pitch class {pc}")
    return min(cands, key=lambda n: abs(n - prev) + pull * abs(n - center))


# ------------------------------------------------------------------ melody
class Mallets:
    """A pool of FM electric-piano notes: carrier and modulator at the same
    frequency (harmonic), the index decaying from a bright attack, plus a
    short 4th-harmonic tine. Notes ring and decay; no note-off."""

    def __init__(self, m: dict, sr: int):
        self.sr, self.m = sr, m
        V = int(m["max_voices"])
        self.freq, self.amp, self.pan = np.zeros(V), np.zeros(V), np.zeros(V)
        self.age = np.zeros(V)
        self.rel = np.full(V, -1.0)  # age at release, -1 = ringing
        self.att = np.ones(V)
        self.index = np.zeros(V)
        self.on = np.zeros(V, bool)
        self.phase = np.zeros(V)
        self.decay = float(m["decay_s"]) * sr
        self.idx_tau = float(m["bright_decay_s"]) * sr
        self.tine_tau = float(m["tine_decay_ms"]) * sr / 1000
        self.reltau = float(m["release_ms"]) * sr / 1000
        self.end_age = self.decay * math.log(10 ** (70 / 20))  # -70 dB

    def add(self, f: float, a: float, pan: float, attack_s: float, index: float) -> None:
        free = np.flatnonzero(~self.on)
        i = free[0] if len(free) else int(np.argmax(self.age))  # steal the oldest
        self.freq[i], self.amp[i], self.pan[i] = f, a, pan
        self.age[i], self.att[i], self.index[i], self.phase[i] = 0.0, max(attack_s * self.sr, 1.0), index, 0.0
        self.rel[i], self.on[i] = -1.0, True

    def release(self) -> None:
        """Legato: the ringing notes fade over release_ms (the next note takes over)."""
        held = self.on & (self.rel < 0)
        self.rel[held] = self.age[held]

    def process(self, n: int) -> np.ndarray:
        out = np.zeros((2, n))
        idx = np.flatnonzero(self.on)
        if not len(idx):
            return out
        age = self.age[idx, None] + np.arange(n)[None, :]
        env = (1.0 - np.exp(-age / self.att[idx, None])) * np.exp(-age / self.decay)
        rel = self.rel[idx, None]
        env = env * np.where(rel >= 0, np.exp(-np.maximum(age - rel, 0.0) / self.reltau), 1.0)
        I = self.index[idx, None] * (0.25 + 0.75 * np.exp(-age / self.idx_tau))
        ph = self.phase[idx, None] + np.cumsum(np.broadcast_to(self.freq[idx, None] / self.sr, (len(idx), n)), axis=1)
        self.phase[idx] = ph[:, -1] % 1.0
        ph = TWO_PI * ph
        s = np.sin(ph + I * np.sin(ph)) + float(self.m["tine_gain"]) * np.exp(-age / self.tine_tau) * np.sin(4 * ph)
        y = self.amp[idx, None] * env * s
        gl, gr = _pan_gains(self.pan[idx])
        out[0], out[1] = gl @ y, gr @ y
        self.age[idx] += n
        done = (self.age[idx] > self.end_age) | ((self.rel[idx] >= 0) & (self.age[idx] - self.rel[idx] > 8.0 * self.reltau))
        self.on[idx[done]] = False
        return out


# ------------------------------------------------------------------ engine
class AmbientEngine:
    meter_names = ("melody", "chime", "pad", "echo", "reverb", "out_rms", "out_peak")

    def __init__(self, cfg: dict, n_bands: int, sr: int | None = None, block: int | None = None, meter: bool = False):
        from .features import playback_rate

        self.cfg = cfg
        A = cfg["ambient"]
        self.A = A
        self.sr = int(sr or cfg["synth"]["sample_rate"])
        self.block = int(block or cfg["synth"]["block"])
        self.en = cfg["enable"]
        self.n_bands = n_bands
        k = A["key"]
        self.key = Key(k["tonic"], k["mode"])

        m = A["melody"]
        self.mel = Mallets(m, self.sr)
        self.lo, self.hi = int(m["range"][0]), int(m["range"][1])
        self.center = 0.5 * (self.lo + self.hi) if m.get("center") is None else float(m["center"])
        self.prev = self.center
        self.samples = 0                 # samples rendered: the engine's clock
        self.last_prompt_note = -math.inf
        self.prompt_gap = float(m["prompt_min_gap_ms"]) * self.sr / 1000

        p = A["pad"]
        notes = [self.key.note(d) for d in p["voicing"]]
        while len(notes) < n_bands:
            notes.append(notes[len(notes) - len(p["voicing"])] + 12)
        pad_cfg = {"drones": {**p, "notes": notes[:n_bands], "drift_cents": 0.0}}
        self.pad_notes = notes[:n_bands]
        self.pad = Drones(pad_cfg, n_bands, self.sr)

        e = A["echo"]
        self.delay_s = float(e["delay_tokens"]) / playback_rate(cfg)
        dms = self.delay_s * 1000.0
        echo_cfg = {"echo": {"delay_min_ms": dms, "delay_max_ms": dms, "delay_glide_ms": 1.0,
                             "damping_hz": e["damping_hz"], "reverb_rt60_s": e["reverb_rt60_s"],
                             "reverb_damping_hz": e["reverb_damping_hz"]}}
        self.delay = PingPong(echo_cfg, self.sr, self.block)
        self.reverb = FDNReverb(echo_cfg, self.sr, self.block)
        self.limiter = Limiter(cfg, self.sr)

        self.oneshots: list[list] = []
        self.chime_cache: dict[float, np.ndarray] = {}
        self.meter = meter
        self.meters: list[tuple] = []
        self.ending = False
        self.fade = 1.0
        self.fade_tau = float(cfg["master"]["end_fade_s"]) * self.sr
        self.fadein_tau = 0.05 * self.sr

    # ---------------------------------------------------------- events
    def _blur(self, e: float) -> float:
        return float(np.clip(e, 0.0, 1.0)) ** float(self.A["blur"]["curve"])

    def token(self, rec: dict, ctrl: dict, is_prompt: bool = False, gain: float = 1.0) -> dict:
        """A token onset: a melody note (maybe a chime). Returns what it played,
        as synth.Engine does, plus "melody": the melody note or None."""
        played = {"notes": [], "accent": None, "melody": None}
        if is_prompt:  # the sweep through a long prompt would be a cluster: thin it out
            if self.samples - self.last_prompt_note < self.prompt_gap:
                return played
            self.last_prompt_note = self.samples
        m = self.A["melody"]
        h = _mix32(int(rec["id"]) ^ 0x68E31DA4)
        note = voice_lead(self.key.pitch_class(token_degree(rec["id"])), self.prev,
                          self.lo, self.hi, self.center, float(m["center_pull"]))
        self.prev = note
        if m["legato"]:
            self.mel.release()
        b = self._blur(ctrl.get("entropy", 0.0)) if self.en["timbre"] else 0.0
        attack = (float(m["attack_ms"]) + (float(m["blur_attack_ms"]) - float(m["attack_ms"])) * b) / 1000
        index = float(m["index"]) + (float(m["blur_index"]) - float(m["index"])) * b
        jitter = float(m["velocity_jitter_db"]) * ((h & 0xFFFF) / 65535.0 * 2.0 - 1.0)
        level = db(float(m["gain_db"]) + jitter) * gain
        pan = float(m["pan_spread"]) * (((h >> 16) & 0xFFFF) / 65535.0 * 2.0 - 1.0)
        self.mel.add(float(midi_hz(note)), level, pan, attack, index)
        played["notes"].append((float(note), float(level), float(pan)))
        played["melody"] = float(note)

        acc = float(ctrl.get("accent", 0.0))
        pb = self.cfg["playback"]
        if self.en["accent"] and acc > 0 and (not is_prompt or pb["prompt_accents"]):
            c = self.A["chime"]
            cnote = float(note) + 12.0 * float(c["octave"])
            wave = self._chime_wave(cnote) * (db(c["gain_db"]) * acc * gain)
            gl, gr = _pan_gains(-pan)
            self.oneshots.append([0, np.stack([gl * wave, gr * wave])])
            played["accent"] = (cnote, acc * gain)
        return played

    def release(self, final: bool = False) -> None:
        """Melody notes ring out on their own; final=True fades the pad."""
        self.ending = self.ending or final

    def resume(self) -> None:
        self.ending = False

    def _chime_wave(self, note: float) -> np.ndarray:
        if note in self.chime_cache:
            return self.chime_cache[note]
        c, sr = self.A["chime"], self.sr
        f = float(midi_hz(note))
        dur = 5.0 * max(c["decays_s"])
        t = np.arange(int(dur * sr)) / sr
        y = np.zeros_like(t)
        for h, amp, dec in zip(c["harmonics"], c["amps"], c["decays_s"]):
            if f * h < 0.45 * sr:
                y += amp * np.sin(TWO_PI * f * h * t) * np.exp(-t / dec)
        y *= np.minimum(1.0, t / (float(c["attack_ms"]) / 1000))
        y /= np.abs(y).max()
        self.chime_cache[note] = y
        return y

    def _oneshots(self, n: int) -> np.ndarray:
        out = np.zeros((2, n))
        keep = []
        for item in self.oneshots:
            pos, wave = item
            seg = wave[:, pos:pos + n]
            out[:, :seg.shape[1]] += seg
            item[0] = pos + n
            if item[0] < wave.shape[1]:
                keep.append(item)
        self.oneshots = keep
        return out

    # ---------------------------------------------------------- audio
    def process(self, n: int, ctrl: dict[str, tuple[float, float]]) -> np.ndarray:
        A = self.A

        def c(name, default=0.0):
            return ctrl.get(name, (default, default))

        melody = self.mel.process(n)
        chime = self._oneshots(n)

        if self.en["drones"]:
            a0 = np.array([c(f"band{b}", 0.5)[0] for b in range(self.n_bands)])
            a1 = np.array([c(f"band{b}", 0.5)[1] for b in range(self.n_bands)])
            pad = self.pad.process(n, a0, a1, 0.0, 0.0)
        else:
            pad = np.zeros((2, n))

        bl = A["blur"]
        if self.en["timbre"]:
            b0, b1 = (self._blur(v) for v in c("entropy"))
        else:
            b0 = b1 = 0.0
        b = np.linspace(b0, b1, n, endpoint=False)
        dry = melody * (1.0 - float(bl["dry_cut"]) * b)

        e = A["echo"]
        if self.en["echo"]:
            r0, r1 = (float(np.clip(v, 0, 1)) for v in c("reach"))
            r = np.linspace(r0, r1, n, endpoint=False)
            send = float(e["send_min"]) + (float(e["send_max"]) - float(e["send_min"])) * r ** float(e["send_curve"])
            fbk = lambda x: e["feedback_min"] + (e["feedback_max"] - e["feedback_min"]) * x
            src = melody + chime
            echo = self.delay.process(src * send, self.delay_s, fbk(r0), fbk(r1))
            rsend = float(e["reverb_send"]) + float(bl["reverb_send"]) * b
            verb = self.reverb.process(src * rsend + float(e["echo_to_reverb"]) * echo + float(e["pad_to_reverb"]) * pad)
            wet = db(e["wet_gain_db"]) * (echo + verb)
        else:
            echo = verb = wet = np.zeros((2, n))

        if self.ending or self.fade < 1.0:
            target, tau = (0.0, self.fade_tau) if self.ending else (1.0, self.fadein_tau)
            f1 = target + (self.fade - target) * math.exp(-n / tau)
            if not self.ending and f1 > 0.9999:
                f1 = 1.0
            pad = pad * np.linspace(self.fade, f1, n, endpoint=False)
            self.fade = f1
        mix = (dry + chime + pad + wet) * db(self.cfg["master"]["gain_db"])
        out = self.limiter.process(mix)
        self.samples += n
        if self.meter:
            rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
            self.meters.append((rms(dry), rms(chime), rms(pad), rms(echo), rms(verb),
                                rms(out), float(np.abs(out).max())))
        return out.T
