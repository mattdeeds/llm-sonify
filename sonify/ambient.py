"""Ambient style: the same signals as the readout engine, in a musical
vocabulary. Same interface as synth.Engine (token / release / resume /
warm / process), so the Player, live mode, OSC, render and plots work
unchanged. live.py sends what token() returns as OSC (/melody, /harmony,
/recall). See docs/plan.md, "Ambient style":

- harmony: a key (tonic + 7-note mode) and a chord from a progression of
           scale-degree roots. Drift sets the harmonic rhythm: each generated
           token's drift above a floor accumulates, and the chord moves on
           when the total is big enough and the chord has lasted long enough.
           A loop (no drift) holds one chord. A drift spike (a switch: a new
           language, section or code block) changes key, home <-> away.
- melody:  the chosen token. A hash picks its scale degree; a sure token
           (low entropy) snaps to the nearest chord tone, an unsure one keeps
           its degree, so uncertainty is heard as notes off the chord. The
           octave nearest the previous note keeps the line close. A soft FM
           electric piano (harmonic partials only), legato. Entropy also
           blurs it: a softer attack, darker, drier, more reverb.
- halo:    the other top-6 candidates, as quiet high chord tones; the more
           evenly the top 6 are split, the louder. One obvious word: silence.
- chime:   a surprisal accent is a harmonic bell an octave above the note.
- pad:     one voice per layer band: bass root, fifth, third, colour (9th).
           Each moves to the nearest note of its new chord tone (a common tone
           holds) and crossfades; a band's activity sets level and brightness.
- echo:    ping-pong delay at a fixed time synced to the token clock (no
           pitch glide); reach sets send and feedback. A long FDN reverb.
- phrase:  (sonify/phrasing.py) content words are held notes; function words,
           the rest of a split word and symbols are short quiet notes over
           them; spaces play nothing. A full stop lands on the tonic and the
           chord goes home; the clock rests after punctuation (features).
- recall:  strong reach quotes the note of the token the model looked back
           to (capture's attn_peak), an octave up, on the off-beat.
"""
from __future__ import annotations

import math

import numpy as np

from .phrasing import pause, weight
from .synth import TWO_PI, FDNReverb, Limiter, PingPong, _mix32, _pan_gains, db, midi_hz

MODES = {
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
}
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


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

    def pitch_classes(self) -> set[int]:
        return {self.pitch_class(d) for d in range(7)}


def token_degree(token_id: int) -> int:
    """A token's scale degree, 0-6: a fixed hash, independent of the readout's."""
    return _mix32(int(token_id) ^ 0x2C1B3C6D) % 7


def voice_lead(pc: int, prev: float, lo: int, hi: int, center: float, pull: float) -> int:
    """The note of pitch class `pc` in [lo, hi] nearest `prev`, with a gentle
    pull toward `center` so the line doesn't park at an edge of the range."""
    cands = [n for n in range(lo, hi + 1) if n % 12 == pc]
    if not cands:
        raise ValueError(f"range {lo}-{hi} holds no pitch class {pc}")
    return min(cands, key=lambda n: abs(n - prev) + pull * abs(n - center))


# ----------------------------------------------------------------- harmony
class Harmony:
    def __init__(self, h: dict, k: dict, sr: int):
        self.h = h
        self.home, self.mode = int(k["tonic"]), k["mode"]
        self.prog = [int(x) for x in h["progression"]]
        self.min_hold = float(h["min_hold_s"]) * sr
        self.min_key_hold = float(h["min_key_hold_s"]) * sr
        self.min_cadence = float(h["cadence_min_s"]) * sr
        self.reset(-math.inf)

    def reset(self, now: float) -> None:
        """Home key, first chord."""
        self.key = Key(self.home, self.mode)
        self.step, self.acc = 0, 0.0
        self.after = None  # where the progression picks up after a cadence
        self.since = self.key_since = now
        self.key_turn = 0

    @property
    def root(self) -> int:
        return self.prog[self.step % len(self.prog)]

    def chord_degrees(self) -> tuple[int, int, int]:
        r = self.root
        return (r % 7, (r + 2) % 7, (r + 4) % 7)

    def chord_pcs(self) -> tuple[int, ...]:
        return tuple(self.key.pitch_class(d) for d in self.chord_degrees())

    def name(self) -> str:
        r, t, f = (self.key.pitch_class(d) for d in self.chord_degrees())
        third, fifth = (t - r) % 12, (f - r) % 12
        return NAMES[r] + ("dim" if fifth == 6 else "m" if third == 3 else "")

    def update(self, drift: float, now: float, move: bool = True) -> str | None:
        """One generated token's drift. Returns "key", "chord" or None.
        move=False (a full stop, which cadences instead): accumulate only."""
        h = self.h
        if drift >= float(h["key_drift"]) and now - self.key_since >= self.min_key_hold:
            steps = h["key_steps"]
            t = self.key.tonic + int(steps[self.key_turn % len(steps)])
            while t > self.home + 5:
                t -= 12
            while t < self.home - 6:
                t += 12
            self.key = Key(t, self.mode)
            self.key_turn += 1
            self.step, self.acc, self.after = 0, 0.0, None
            self.since = self.key_since = now
            return "key"
        self.acc += max(0.0, drift - float(h["drift_floor"]))
        if move and self.acc >= float(h["change_at"]) and now - self.since >= self.min_hold:
            was = self.root
            self.step = self.step + 1 if self.after is None else self.after
            self.after = None
            while self.root == was and len(set(self.prog)) > 1:
                self.step += 1
            self.acc = 0.0
            self.since = now
            return "chord"
        return None

    def cadence(self, now: float) -> str | None:
        """A full stop: back to the first chord (the tonic), unless the chord
        has only just changed (then it holds into the next sentence). The
        next drift change picks the progression up where it left off; drift
        keeps accumulating across sentences. Returns "cadence" if it moved."""
        if self.root == self.prog[0] or now - self.since < self.min_cadence:
            return None
        self.after = self.step + 1
        self.step = 0
        self.since = now
        return "cadence"

    def snap(self, degree: int, h: int) -> int:
        """The chord tone nearest `degree` (in scale steps, around the octave);
        ties go up or down by the hash bit."""
        d = degree % 7
        best, best_dist = d, 99
        for c in self.chord_degrees():
            for cand in (c - 7, c, c + 7):
                dist = abs(cand - d)
                if dist < best_dist or (dist == best_dist and (cand > d) == bool(h & 1)):
                    best, best_dist = cand, dist
        return best


# ------------------------------------------------------------------ voices
class Mallets:
    """A pool of FM electric-piano notes: carrier and modulator at the same
    frequency (harmonic), the index decaying from a bright attack, plus a
    short 4th-harmonic tine. Notes ring and decay, or fade on release(), or
    after their own hold time. Each note has a group, so a short note can
    release the short notes before it without cutting off a held one."""

    def __init__(self, m: dict, sr: int):
        self.sr, self.m = sr, m
        V = int(m["max_voices"])
        self.freq, self.amp, self.pan = np.zeros(V), np.zeros(V), np.zeros(V)
        self.age = np.zeros(V)
        self.rel = np.full(V, -1.0)  # age at release, -1 = ringing
        self.att = np.ones(V)
        self.index = np.zeros(V)
        self.reltau_v = np.ones(V)
        self.group = np.zeros(V, int)
        self.on = np.zeros(V, bool)
        self.phase = np.zeros(V)
        self.decay = float(m["decay_s"]) * sr
        self.idx_tau = float(m["bright_decay_s"]) * sr
        self.tine_tau = float(m["tine_decay_ms"]) * sr / 1000
        self.reltau = float(m["release_ms"]) * sr / 1000
        self.end_age = self.decay * math.log(10 ** (70 / 20))  # -70 dB

    def add(self, f: float, a: float, pan: float, attack_s: float, index: float, hold_s: float | None = None,
            release_s: float | None = None, delay_s: float = 0.0, group: int = 0) -> None:
        """A note. hold_s: it releases on its own this long after it starts.
        delay_s: it starts this long after now."""
        free = np.flatnonzero(~self.on)
        i = free[0] if len(free) else int(np.argmax(self.age))  # steal the oldest
        self.freq[i], self.amp[i], self.pan[i] = f, a, pan
        self.age[i], self.att[i], self.index[i], self.phase[i] = -delay_s * self.sr, max(attack_s * self.sr, 1.0), index, 0.0
        self.rel[i] = -1.0 if hold_s is None else hold_s * self.sr
        self.reltau_v[i] = self.reltau if release_s is None else max(release_s * self.sr, 1.0)
        self.group[i], self.on[i] = group, True

    def release(self, groups: tuple[int, ...] | None = None) -> None:
        """Legato: the ringing notes (of these groups) fade over their release time."""
        sel = self.on if groups is None else self.on & np.isin(self.group, groups)
        cut = sel & ((self.rel < 0) | (self.rel > self.age))
        self.rel[cut] = np.maximum(self.age[cut], 0.0)

    def process(self, n: int) -> np.ndarray:
        out = np.zeros((2, n))
        idx = np.flatnonzero(self.on)
        if not len(idx):
            return out
        age0 = self.age[idx, None] + np.arange(n)[None, :]
        age = np.maximum(age0, 0.0)  # a delayed note is silent until it starts
        env = (age0 >= 0) * (1.0 - np.exp(-age / self.att[idx, None])) * np.exp(-age / self.decay)
        rel = self.rel[idx, None]
        env = env * np.where(rel >= 0, np.exp(-np.maximum(age - rel, 0.0) / self.reltau_v[idx, None]), 1.0)
        I = self.index[idx, None] * (0.25 + 0.75 * np.exp(-age / self.idx_tau))
        ph = self.phase[idx, None] + np.cumsum(np.broadcast_to(self.freq[idx, None] / self.sr, (len(idx), n)), axis=1)
        self.phase[idx] = ph[:, -1] % 1.0
        ph = TWO_PI * ph
        s = np.sin(ph + I * np.sin(ph))
        if float(self.m["tine_gain"]):
            s = s + float(self.m["tine_gain"]) * np.exp(-age / self.tine_tau) * np.sin(4 * ph)
        y = self.amp[idx, None] * env * s
        gl, gr = _pan_gains(self.pan[idx])
        out[0], out[1] = gl @ y, gr @ y
        self.age[idx] += n
        done = (self.age[idx] > self.end_age) | ((self.rel[idx] >= 0) & (self.age[idx] - self.rel[idx] > 8.0 * self.reltau_v[idx]))
        self.on[idx[done]] = False
        return out


class Pad:
    """One voice per layer band. Each note is two detuned copies of an
    additive saw through a spectral lowpass (as synth.Drones). A voice that
    changes note crossfades (equal power, xfade_s) from the old note to the
    new one; a few slots per voice let crossfades overlap."""

    SLOTS = 3

    def __init__(self, p: dict, notes: list[int], sr: int):
        self.p, self.sr = p, sr
        B, S = len(notes), self.SLOTS
        self.B = B
        self.note = [int(x) for x in notes]
        self.f = np.zeros((B, S))
        self.g = np.zeros((B, S))      # crossfade position 0..1 of each slot
        self.tgt = np.zeros((B, S))
        self.phase = np.zeros((B, S, 2))
        self.f[:, 0] = midi_hz(self.note)
        self.g[:, 0] = self.tgt[:, 0] = 1.0
        self.rate = 1.0 / (float(p["xfade_s"]) * sr)
        self.H = int(p["harmonics"])
        self.h = np.arange(1, self.H + 1, dtype=float)
        pans = list(p["pans"]) + [0.0] * B
        self.pan = np.array(pans[:B], float)
        self.r = 2.0 ** (float(p["detune_cents"]) / 2400.0)

    def set(self, b: int, note: int) -> None:
        if note == self.note[b]:
            return
        self.note[b] = note
        self.tgt[b] = 0.0
        f = float(midi_hz(note))
        back = np.flatnonzero((self.g[b] > 0) & (self.f[b] == f))
        if len(back):  # back to a note that is still fading out (a quick cadence): fade it back in
            self.tgt[b, back[0]] = 1.0
            return
        s = int(np.argmin(self.g[b]))  # the quietest slot (silent unless crossfades pile up)
        self.f[b, s] = f
        self.phase[b, s] = 0.0
        self.g[b, s], self.tgt[b, s] = 0.0, 1.0

    def process(self, n: int, act0: np.ndarray, act1: np.ndarray) -> np.ndarray:
        p = self.p
        a = np.linspace(act0, act1, n, endpoint=False, axis=-1)  # [B, n]
        lvl = db(p["gain_db"]) * (p["floor"] + (1.0 - p["floor"]) * np.clip(a, 0, 1) ** p["curve"])
        bright = p["bright_min"] + (p["bright_max"] - p["bright_min"]) * np.clip(0.5 * (act0 + act1), 0, 1)
        out = np.zeros((2, n))
        for b in range(self.B):
            w = (1.0 / self.h) / (1.0 + (self.h / bright[b]) ** 4)
            w /= np.sqrt((w ** 2).sum())
            for s in range(self.SLOTS):
                g0, t = self.g[b, s], self.tgt[b, s]
                if g0 == 0.0 and t == 0.0:
                    continue
                g1 = min(g0 + self.rate * n, t) if t > g0 else max(g0 - self.rate * n, t)
                ramp = np.sin(0.5 * math.pi * np.linspace(g0, g1, n, endpoint=False))
                self.g[b, s] = g1
                for c, (ratio, side) in enumerate(((self.r, -1.0), (1.0 / self.r, 1.0))):
                    ph = self.phase[b, s, c] + np.cumsum(np.full(n, self.f[b, s] * ratio / self.sr))
                    self.phase[b, s, c] = ph[-1] % 1.0
                    sig = w @ np.sin(TWO_PI * self.h[:, None] * ph[None, :])
                    gl, gr = _pan_gains(self.pan[b] + 0.5 * side)
                    y = lvl[b] * ramp * sig
                    out[0] += gl * y
                    out[1] += gr * y
        return out


# ------------------------------------------------------------------ engine
class AmbientEngine:
    meter_names = ("melody", "halo", "recall", "chime", "pad", "echo", "reverb", "out_rms", "out_peak")

    def __init__(self, cfg: dict, n_bands: int, sr: int | None = None, block: int | None = None, meter: bool = False):
        from .features import playback_rate

        self.cfg = cfg
        A = cfg["ambient"]
        self.A = A
        self.sr = int(sr or cfg["synth"]["sample_rate"])
        self.block = int(block or cfg["synth"]["block"])
        self.en = cfg["enable"]
        self.n_bands = n_bands
        self.samples = 0                 # samples rendered: the engine's clock
        self.harm = Harmony(A["harmony"], A["key"], self.sr)

        m = A["melody"]
        self.mel = Mallets(m, self.sr)
        self.lo, self.hi = int(m["range"][0]), int(m["range"][1])
        self.center = 0.5 * (self.lo + self.hi) if m.get("center") is None else float(m["center"])
        self.prev = self.center
        self.last_prompt_note = -math.inf
        self.prompt_gap = float(m["prompt_min_gap_ms"]) * self.sr / 1000

        hl = A["halo"]
        self.halo = Mallets({**hl, "tine_gain": 0.0, "tine_decay_ms": 1.0}, self.sr)
        self.recall = Mallets(A["recall"], self.sr)
        self.history: dict[int, tuple[int, int, float]] = {}  # token position -> (degree, note, pan)
        self.prev_text: str | None = None
        self.rate = playback_rate(cfg)

        p = A["pad"]
        roles, ranges = list(p["roles"]), [list(r) for r in p["ranges"]]
        while len(roles) < n_bands:  # more bands than voices: repeat the top voices an octave up
            j = len(roles) - len(p["roles"])
            roles.append(roles[j])
            ranges.append([ranges[j][0] + 12, ranges[j][1] + 12])
        self.pad_roles, self.pad_ranges = roles[:n_bands], ranges[:n_bands]
        self.low_limit = int(p["low_limit"])
        self.pad = Pad(p, self._pad_voicing(None), self.sr)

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
        self.fadein_tau = float(p.get("fade_in_s", 0.05)) * self.sr  # live: the pad swells back for a new prompt

    # -------------------------------------------------------- harmony
    def _pad_voicing(self, current: list[int] | None) -> list[int]:
        """Each pad voice's note for the current chord. The bass takes the
        root; the upper voices share out the other roles in whichever order
        moves them least in total (a common tone holds, the rest step), each
        to the nearest note of its tone inside its own range."""
        from itertools import permutations

        r = self.harm.root
        mids = [0.5 * (lo + hi) for lo, hi in self.pad_ranges]
        prev = mids if current is None else list(current)

        def place(b, role):
            lo, hi = self.pad_ranges[b]
            return voice_lead(self.harm.key.pitch_class(r + int(role)), prev[b], int(lo), int(hi), mids[b], 0.0)

        upper = list(range(1, min(4, len(self.pad_roles))))
        best, best_cost = None, math.inf
        for perm in permutations([self.pad_roles[b] for b in upper]):
            notes = [place(b, role) for b, role in zip(upper, perm)]
            cost = sum(abs(n - prev[b]) for b, n in zip(upper, notes))
            # low interval limit: below low_limit only the root and fifth (a low third is mud)
            bass = place(0, self.pad_roles[0])
            cost += 24.0 * sum(n < self.low_limit and (n - bass) % 12 not in (0, 7) for n in notes)
            # no minor 2nds or 9ths between voices (a major 7th spread is fine)
            allv = [bass] + notes
            cost += 24.0 * sum(abs(x - y) in (1, 13) for i, x in enumerate(allv) for y in allv[i + 1:])
            if current is None:
                cost = 0.0 if list(perm) == [self.pad_roles[b] for b in upper] else math.inf
            if cost < best_cost:
                best, best_cost = dict(zip(upper, notes)), cost
        return [best[b] if b in best else place(b, self.pad_roles[b]) for b in range(len(self.pad_roles))]

    def _revoice(self) -> None:
        for b, note in enumerate(self._pad_voicing(self.pad.note)):
            self.pad.set(b, note)

    # ---------------------------------------------------------- events
    def _blur(self, e: float) -> float:
        return float(np.clip(e, 0.0, 1.0)) ** float(self.A["blur"]["curve"])

    def _pick(self, rec: dict, e: float, h: int, p: str | None) -> tuple[int, int]:
        """(scale degree, MIDI note) for a token: its hash degree, snapped to
        the chord if the model is sure, the tonic if it ends a sentence; the
        octave nearest the last note."""
        if p == "stop" and self.en.get("phrase", True):
            deg = 0
        else:
            deg = token_degree(rec["id"])
            if e < float(self.A["harmony"]["snap_below"]):
                deg = self.harm.snap(deg, h >> 8)
        m = self.A["melody"]
        note = voice_lead(self.harm.key.pitch_class(deg), self.prev, self.lo, self.hi, self.center,
                          float(m["center_pull"]))
        return deg, note

    def token(self, rec: dict, ctrl: dict, is_prompt: bool = False, gain: float = 1.0) -> dict:
        """A token onset. Returns what it played, as synth.Engine does
        ({"notes", "accent", "melody"}), plus "chord" (its name), "chord_pcs",
        "key" (the tonic, MIDI), "pad" (the pad's notes, bass first),
        "change" ("chord", "key", "cadence" or None), "weight" and "pause"
        (sonify/phrasing.py), "level" and "hold" (the melody note's level and,
        for a light note, how long it is held; None for a held word note) and
        "recall" ((note, level, source position, delay in s) or None)."""
        played = {"notes": [], "accent": None, "melody": None, "change": None, "recall": None,
                  "level": None, "hold": None}
        m = self.A["melody"]
        h = _mix32(int(rec["id"]) ^ 0x68E31DA4)
        e = float(ctrl.get("entropy", 0.0))
        pan = float(m["pan_spread"]) * (((h >> 16) & 0xFFFF) / 65535.0 * 2.0 - 1.0)
        pos = int(rec.get("pos", -2)) + 1  # this token's position in the sequence
        phrase = self.en.get("phrase", True)
        text = rec.get("text", "")

        if is_prompt:  # the sweep through a long prompt would be a cluster: thin it out
            p, w = None, "word"
            if self.samples - self.last_prompt_note < self.prompt_gap:
                self.history[pos] = (*self._pick(rec, e, h, None), pan)  # for recall, unplayed
                played.update(self._harmony(), weight="none", pause=None)
                return played
            self.last_prompt_note = self.samples
        else:
            p = pause(text) if phrase else None
            w = weight(text, self.prev_text, p) if phrase else "word"
            self.prev_text = text
            if self.en["drift"]:
                played["change"] = self.harm.update(float(ctrl.get("drift", 0.0)), self.samples, move=p != "stop")
            if p == "stop":
                played["change"] = self.harm.cadence(self.samples) or played["change"]
            if played["change"]:
                self._revoice()
        played.update(self._harmony(), weight=w, pause=p)

        note = None
        if w != "none":
            deg, note = self._pick(rec, e, h, p)
            self.prev = note
            self.history[pos] = (deg, note, pan)
            b = self._blur(e) if self.en["timbre"] else 0.0
            attack = (float(m["attack_ms"]) + (float(m["blur_attack_ms"]) - float(m["attack_ms"])) * b) / 1000
            index = float(m["index"]) + (float(m["blur_index"]) - float(m["index"])) * b
            jitter = float(m["velocity_jitter_db"]) * ((h & 0xFFFF) / 65535.0 * 2.0 - 1.0)
            level = db(float(m["gain_db"]) + jitter) * gain
            if w == "light":  # short and quiet; the held word note rings on under it
                ph = self.A["phrase"]
                level *= db(ph["light_gain_db"])
                if m["legato"]:
                    self.mel.release((1,))
                played["hold"] = float(ph["light_hold_ms"]) / 1000
                self.mel.add(float(midi_hz(note)), level, pan, attack, index, hold_s=played["hold"],
                             release_s=float(ph["light_release_ms"]) / 1000, group=1)
            else:
                if m["legato"]:
                    self.mel.release()
                self.mel.add(float(midi_hz(note)), level, pan, attack, index)
            played["notes"].append((float(note), float(level), float(pan)))
            played["melody"], played["level"] = float(note), float(level)

        if not is_prompt:
            self.halo.release()
            if self.en["chord"]:
                self._halo(rec, played)
            if self.en.get("recall", True) and self.en["echo"]:
                self._recall(rec, ctrl, played, gain)

        acc = float(ctrl.get("accent", 0.0))
        pb = self.cfg["playback"]
        if self.en["accent"] and acc > 0 and (not is_prompt or pb["prompt_accents"]):
            c = self.A["chime"]
            cnote = float(self.prev if note is None else note) + 12.0 * float(c["octave"])
            wave = self._chime_wave(cnote) * (db(c["gain_db"]) * acc * gain)
            gl, gr = _pan_gains(-pan)
            self.oneshots.append([0, np.stack([gl * wave, gr * wave])])
            played["accent"] = (cnote, acc * gain)
        return played

    def _recall(self, rec: dict, ctrl: dict, played: dict, gain: float) -> None:
        """Strong reach: replay, softly and an octave up, the note that sounded
        where the model looked back to (its scale degree, in today's key),
        on the off-beat and on the other side."""
        rc = self.A["recall"]
        r, thr = float(ctrl.get("reach", 0.0)), float(rc["threshold"])
        peaks, reach = rec.get("attn_peak"), rec.get("attn_reach_max")
        if r <= thr or not peaks or not reach:
            return
        L = len(peaks)
        lo, hi = self.cfg["features"]["reach_depth"]
        layers = range(int(round(lo * L)), int(round(hi * L)))
        k = int(peaks[max(layers, key=lambda l: reach[l])])
        if int(rec["pos"]) - k < int(rc["min_back"]) or k not in self.history:
            return
        deg, src_note, src_pan = self.history[k]
        a, b = (int(x) for x in rc["range"])
        note = voice_lead(self.harm.key.pitch_class(deg), src_note + 12 * int(rc["octave"]), a, b, 0.5 * (a + b), 0.0)
        level = db(rc["gain_db"]) * ((r - thr) / (1.0 - thr)) ** float(rc["curve"]) * gain
        delay = float(rc["offset_tokens"]) / self.rate
        self.recall.release()
        self.recall.add(float(midi_hz(note)), level, -src_pan, float(rc["attack_ms"]) / 1000, float(rc["index"]),
                        delay_s=delay)
        played["recall"] = (float(note), float(level), k, delay)

    def _halo(self, rec: dict, played: dict) -> None:
        """The other top-k candidates as high chord tones, louder the more
        evenly the top k are split."""
        hl = self.A["halo"]
        ps = np.maximum(np.array(rec["topk"]["p"], float), 1e-9)
        q = ps / ps.sum()
        spread = float(-(q * np.log(q)).sum() / math.log(len(q))) if len(q) > 1 else 0.0
        level = db(hl["gain_db"]) * spread ** float(hl["curve"])
        alts = [(tid, p) for tid, p in zip(rec["topk"]["ids"], rec["topk"]["p"]) if tid != rec["id"]]
        if level < db(-80) or not alts:
            return
        w = np.maximum(np.array([p for _, p in alts], float), 1e-9) ** float(hl["prob_gamma"])
        w /= np.sqrt((w ** 2).sum())
        lo, hi = int(hl["range"][0]), int(hl["range"][1])
        attack = float(hl["attack_ms"]) / 1000
        for r, ((tid, _), wi) in enumerate(zip(alts, w)):
            hh = _mix32(int(tid) ^ 0x1B873593)
            pc = self.harm.key.pitch_class(self.harm.snap(token_degree(tid), hh))
            cands = [x for x in range(lo, hi + 1) if x % 12 == pc]
            note = cands[(hh >> 4) % len(cands)]
            pan = float(hl["pan_spread"]) * ((r + 2) // 2) / 3.0 * (1.0 if r % 2 else -1.0)
            self.halo.add(float(midi_hz(note)), level * wi, pan, attack, float(hl["index"]))
            played["notes"].append((float(note), float(level * wi), float(pan)))

    def release(self, final: bool = False) -> None:
        """Melody notes ring out on their own; final=True fades the pad."""
        self.ending = self.ending or final

    def _harmony(self) -> dict:
        return {"chord": self.harm.name(), "chord_pcs": self.harm.chord_pcs(), "key": self.harm.key.tonic,
                "pad": list(self.pad.note)}

    def resume(self) -> None:
        """Live mode, a new prompt: the state a fresh engine starts in (home
        key, first chord, the melody mid-range, nothing to recall), so each
        prompt plays as its offline render does. Echo and reverb ring on,
        and the pad swells back in if it had faded (crossfading to the
        opening voicing)."""
        self.ending = False
        self.harm.reset(-math.inf)
        for b, note in enumerate(self._pad_voicing(None)):
            self.pad.set(b, note)
        self.history.clear()
        self.prev_text = None
        self.prev = self.center
        self.last_prompt_note = -math.inf

    def warm(self) -> None:
        """Live mode: make every chime wave now (~10 ms each), not in the
        audio callback. The chime sits an octave over a melody note."""
        o = 12 * int(self.A["chime"]["octave"])
        for note in range(self.lo, self.hi + 1):
            self._chime_wave(float(note + o))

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
        halo = self.halo.process(n)
        recall = self.recall.process(n)
        chime = self._oneshots(n)

        if self.en["drones"]:
            a0 = np.array([c(f"band{b}", 0.5)[0] for b in range(self.n_bands)])
            a1 = np.array([c(f"band{b}", 0.5)[1] for b in range(self.n_bands)])
            pad = self.pad.process(n, a0, a1)
        else:
            pad = np.zeros((2, n))

        # The end fade (and live mode's swell back in), before the pad
        # reaches the reverb: faded after it, the reverb went on being fed
        # and left a faint wash after the final release that never stopped.
        if self.ending or self.fade < 1.0:
            target, tau = (0.0, self.fade_tau) if self.ending else (1.0, self.fadein_tau)
            f1 = target + (self.fade - target) * math.exp(-n / tau)
            if not self.ending and f1 > 0.9999:
                f1 = 1.0
            pad = pad * np.linspace(self.fade, f1, n, endpoint=False)
            self.fade = f1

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
            src = melody + chime + float(e["halo_send"]) * halo + float(e["recall_send"]) * recall
            echo = self.delay.process(src * send, self.delay_s, fbk(r0), fbk(r1))
            rsend = float(e["reverb_send"]) + float(bl["reverb_send"]) * b
            verb = self.reverb.process(src * rsend + float(e["halo_to_reverb"]) * (halo + recall)
                                       + float(e["echo_to_reverb"]) * echo + float(e["pad_to_reverb"]) * pad)
            wet = db(e["wet_gain_db"]) * (echo + verb)
        else:
            echo = verb = wet = np.zeros((2, n))

        mix = (dry + halo + recall + chime + pad + wet) * db(self.cfg["master"]["gain_db"])
        out = self.limiter.process(mix)
        self.samples += n
        if self.meter:
            rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
            self.meters.append((rms(dry), rms(halo), rms(recall), rms(chime), rms(pad), rms(echo), rms(verb),
                                rms(out), float(np.abs(out).max())))
        return out.T
