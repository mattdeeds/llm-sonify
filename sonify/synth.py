"""Block-based numpy synth: control signals in, stereo audio out.

The same Engine renders offline (render_trace) and live (live.py): tokens
arrive as events (`Engine.token`), continuous controls arrive per block as
(start, end) values that are interpolated across the block.

Voices
- chord:  one note per top-k candidate, level ~ probability; pitch is a hash
          of the token id into the scale, so a token always plays the same
          note. Entropy sets timbre: soft harmonic FM when sure; detuned
          copies, inharmonic partials and inharmonic FM when unsure.
- noise:  band-passed noise that fades in with entropy.
- accent: a struck modal "pluck" for surprising tokens.
- drones: one per layer band, early low, late high; band activity sets level
          and brightness (a spectral lowpass over additive harmonics, so
          nothing aliases). Drift widens the beating between their copies.
- echo:   ping-pong delay and an FDN reverb; reach sets send, feedback and
          delay time.
- master: lookahead limiter, ceiling from [master].
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.signal import lfilter, lfilter_zi

TWO_PI = 2.0 * math.pi


def db(x: float) -> float:
    return 10.0 ** (float(x) / 20.0)


def midi_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, float) - 69.0) / 12.0)


def _mix32(x: int) -> int:
    """A fixed 32-bit integer hash (stable across runs, unlike hash())."""
    x &= 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def token_note(token_id: int, cfg: dict) -> float:
    """MIDI note for a token: a deterministic hash into the scale."""
    c = cfg["chord"]
    scale = c["scale"]
    n = len(scale) * int(c["octaves"]) + 1  # +1: the top root
    deg = _mix32(int(token_id)) % n
    octv, step = divmod(deg, len(scale))
    return float(c["base_note"]) + 12.0 * octv + float(scale[step])


def token_side(token_id: int) -> float:
    return 1.0 if _mix32(int(token_id) ^ 0x5BD1E995) & 1 else -1.0


def _pan_gains(pan):
    th = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi / 4.0)
    return np.cos(th), np.sin(th)


def _onepole_lp(hz: float, sr: int):
    a = math.exp(-TWO_PI * hz / sr)
    return np.array([1.0 - a]), np.array([1.0, -a])


def _bandpass(hz: float, q: float, sr: int):
    w = TWO_PI * hz / sr
    alpha = math.sin(w) / (2.0 * q)
    b = np.array([alpha, 0.0, -alpha])
    a = np.array([1.0 + alpha, -2.0 * math.cos(w), 1.0 - alpha])
    return b / a[0], a / a[0]


# ------------------------------------------------------------------ chord
class ChordVoices:
    """A pool of notes. Each note: carrier phase-modulated by a harmonic and
    an inharmonic modulator, two detuned copies, two inharmonic partials."""

    N_SUB = 7  # carrier, mod harmonic, mod inharmonic, det+, det-, partial1, partial2

    def __init__(self, cfg: dict, sr: int):
        c, t = cfg["chord"], cfg["timbre"]
        self.sr = sr
        V = int(c["max_voices"])
        self.freq = np.zeros(V)
        self.amp = np.zeros(V)
        self.pan = np.zeros(V)
        self.age = np.zeros(V)  # samples since onset
        self.rel = np.full(V, -1.0)  # age at release, -1 = held
        self.on = np.zeros(V, bool)
        self.phase = np.zeros((V, self.N_SUB))
        self.att = float(c["attack_ms"]) * sr / 1000
        self.dec = float(c["decay_ms"]) * sr / 1000
        self.sus = float(c["sustain"])
        self.reltau = float(c["release_ms"]) * sr / 1000
        self.t = t
        self.partials = np.array(t["partials"], float)
        self.pgains = np.array(t["partial_gains"], float)

    def add(self, f: float, a: float, pan: float) -> None:
        free = np.flatnonzero(~self.on)
        if len(free):
            i = free[0]
        else:  # steal: the released voice furthest into its release, else the oldest
            released = np.flatnonzero(self.rel >= 0)
            i = released[np.argmax(self.age[released] - self.rel[released])] if len(released) else np.argmax(self.age)
        self.freq[i], self.amp[i], self.pan[i] = f, a, pan
        self.age[i], self.rel[i], self.on[i] = 0.0, -1.0, True
        self.phase[i] = 0.0

    def release(self) -> None:
        held = self.on & (self.rel < 0)
        self.rel[held] = self.age[held]

    def process(self, n: int, e0: float, e1: float) -> np.ndarray:
        out = np.zeros((2, n))
        idx = np.flatnonzero(self.on)
        if not len(idx):
            return out
        t = self.t
        e = np.linspace(e0, e1, n, endpoint=False)  # shaped entropy, [n]
        age = self.age[idx, None] + np.arange(n)[None, :]
        env = (1.0 - np.exp(-age / self.att)) * (self.sus + (1.0 - self.sus) * np.exp(-age / self.dec))
        rel = self.rel[idx, None]
        env = env * np.where(rel >= 0, np.exp(-np.maximum(age - rel, 0.0) / self.reltau), 1.0)

        det = 2.0 ** (float(t["detune_cents"]) * e / 1200.0)
        ratios = np.empty((self.N_SUB, n))
        ratios[0] = ratios[1] = 1.0
        ratios[2] = float(t["fm_noisy_ratio"])
        ratios[3], ratios[4] = det, 1.0 / det
        ratios[5], ratios[6] = self.partials[0], self.partials[1]
        inc = self.freq[idx, None, None] * ratios[None] / self.sr  # [V, 7, n]
        ph = self.phase[idx, :, None] + np.cumsum(inc, axis=2)
        self.phase[idx] = ph[:, :, -1] % 1.0
        ph = TWO_PI * ph

        ih = float(t["fm_clean_index"]) * (1.0 - e)
        ii = float(t["fm_noisy_index"]) * e
        dg = float(t["detune_gain"]) * e
        pg = self.pgains[:, None] * e[None, :]
        s = np.sin(ph[:, 0] + ih * np.sin(ph[:, 1]) + ii * np.sin(ph[:, 2]))
        s += dg * (np.sin(ph[:, 3]) + np.sin(ph[:, 4]))
        s += pg[0] * np.sin(ph[:, 5]) + pg[1] * np.sin(ph[:, 6])
        s /= np.sqrt(1.0 + 2.0 * dg ** 2 + (pg ** 2).sum(0))  # same loudness clean or rough

        y = self.amp[idx, None] * env * s
        gl, gr = _pan_gains(self.pan[idx])
        out[0] = gl @ y
        out[1] = gr @ y

        self.age[idx] += n
        done = (self.rel[idx] >= 0) & (self.age[idx] - self.rel[idx] > 7.0 * self.reltau)
        self.on[idx[done]] = False
        return out


# ----------------------------------------------------------------- drones
class Drones:
    def __init__(self, cfg: dict, n_bands: int, sr: int):
        d = cfg["drones"]
        self.sr, self.d = sr, d
        notes = list(d["notes"])
        while len(notes) < n_bands:
            notes.append(notes[len(notes) - len(d["notes"])] + 12)
        self.f = midi_hz(notes[:n_bands])
        pans = list(d["pans"]) + [0.0] * n_bands
        self.pan = np.array(pans[:n_bands], float)
        self.H = int(d["harmonics"])
        self.h = np.arange(1, self.H + 1, dtype=float)
        self.phase = np.zeros((n_bands, 2))  # two copies per band
        self.n_bands = n_bands

    def process(self, n: int, act0: np.ndarray, act1: np.ndarray, drift0: float, drift1: float) -> np.ndarray:
        d = self.d
        a = np.linspace(act0, act1, n, endpoint=False, axis=-1)  # [B, n]
        lvl = db(d["gain_db"]) * (d["floor"] + (1.0 - d["floor"]) * np.clip(a, 0, 1) ** d["curve"])
        drift = np.linspace(drift0, drift1, n, endpoint=False)
        cents = float(d["detune_cents"]) + float(d["drift_cents"]) * drift ** 2  # [n]
        r = 2.0 ** (cents / 2400.0)  # each copy moves half the spread
        out = np.zeros((2, n))
        bright = d["bright_min"] + (d["bright_max"] - d["bright_min"]) * np.clip(0.5 * (act0 + act1), 0, 1)  # [B]
        for b in range(self.n_bands):
            # Spectral lowpass: 1/h saw slope times a 4th-order rolloff at `bright` harmonics.
            w = (1.0 / self.h) / (1.0 + (self.h / bright[b]) ** 4)
            w /= np.sqrt((w ** 2).sum())
            for c, (ratio, side) in enumerate(((r, -1.0), (1.0 / r, 1.0))):
                ph = self.phase[b, c] + np.cumsum(self.f[b] * ratio / self.sr * np.ones(n))
                self.phase[b, c] = ph[-1] % 1.0
                s = w @ np.sin(TWO_PI * self.h[:, None] * ph[None, :])
                gl, gr = _pan_gains(self.pan[b] + 0.5 * side)
                out[0] += gl * lvl[b] * s
                out[1] += gr * lvl[b] * s
        return out


# ------------------------------------------------------------------ echo
class PingPong:
    """Stereo ping-pong delay with a gliding delay time and damped feedback.
    Delay time must exceed the block length: reads then only touch samples
    written in earlier blocks, so a whole block is computed at once."""

    def __init__(self, cfg: dict, sr: int, block: int):
        e = cfg["echo"]
        self.sr = sr
        self.M = int(e["delay_max_ms"] * sr / 1000) + 2 * block + 8
        self.buf = np.zeros((2, self.M))
        self.w = 0
        self.d = float(e["delay_min_ms"]) * sr / 1000
        self.glide = float(e["delay_glide_ms"]) * sr / 1000
        self.b, self.a = _onepole_lp(float(e["damping_hz"]), sr)
        self.zi = np.zeros((2, 1))
        assert self.d > block, "delay_min_ms must exceed one block"

    def process(self, x: np.ndarray, d_target_s: float, fb0: float, fb1: float) -> np.ndarray:
        n = x.shape[1]
        d_end = self.d + (d_target_s * self.sr - self.d) * (1.0 - math.exp(-n / self.glide))
        d = np.linspace(self.d, d_end, n, endpoint=False)
        self.d = d_end
        pos = self.w + np.arange(n) - d
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        read = self.buf[:, i0 % self.M] * (1.0 - fr) + self.buf[:, (i0 + 1) % self.M] * fr
        damped, self.zi = lfilter(self.b, self.a, read, axis=1, zi=self.zi)
        fb = np.linspace(fb0, fb1, n, endpoint=False)
        self.buf[:, (self.w + np.arange(n)) % self.M] = x + fb * damped[::-1]  # L feeds R, R feeds L
        self.w = (self.w + n) % self.M
        return read


class FDNReverb:
    LENGTHS = (1559, 1801, 2053, 2311, 2591, 2833, 3079, 3343)

    def __init__(self, cfg: dict, sr: int, block: int):
        e = cfg["echo"]
        scale = sr / 48000.0
        self.L = np.array([int(l * scale) for l in self.LENGTHS])
        assert self.L.min() > block
        self.M = int(self.L.max()) + block + 8
        self.buf = np.zeros((len(self.L), self.M))
        self.w = 0
        self.g = 10.0 ** (-3.0 * self.L / (sr * float(e["reverb_rt60_s"])))
        n = len(self.L)
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        self.H = H / math.sqrt(n)
        self.b, self.a = _onepole_lp(float(e["reverb_damping_hz"]), sr)
        self.zi = np.zeros((n, 1))

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[1]
        rows = np.arange(len(self.L))[:, None]
        ridx = (self.w - self.L[:, None] + np.arange(n)[None, :]) % self.M
        read = self.buf[rows, ridx]
        damped, self.zi = lfilter(self.b, self.a, read, axis=1, zi=self.zi)
        fb = self.H @ (damped * self.g[:, None])
        u = np.tile(x, (len(self.L) // 2, 1)) * 0.5
        self.buf[rows, (self.w + np.arange(n)[None, :]) % self.M] = fb + u
        self.w = (self.w + n) % self.M
        return np.stack([read[0::2].sum(0), read[1::2].sum(0)]) * (2.0 / len(self.L))


# --------------------------------------------------------------- limiter
class Limiter:
    """Lookahead peak limiter. Output is delayed by `L` samples.

    g_min[k] = min(required gain over [k, k+L)); a box average of g_min over
    the last L samples is then <= the required gain at every sample, because
    every window in the average contains it. A one-pole on top only slows the
    release (the min with the box keeps it safe). A hard clip at the ceiling
    is a last resort and is counted."""

    def __init__(self, cfg: dict, sr: int):
        m = cfg["master"]
        self.ceil = db(m["ceiling_dbfs"])
        self.L = max(2, int(m["lookahead_ms"] * sr / 1000))
        self.tail_x = np.zeros((2, self.L))
        self.tail_req = np.ones(self.L)
        self.tail_gmin = np.ones(self.L - 1)
        a = math.exp(-1.0 / (m["release_ms"] * sr / 1000))
        self.rb, self.ra = np.array([1.0 - a]), np.array([1.0, -a])
        self.zi = lfilter_zi(self.rb, self.ra)
        self.clipped = 0
        self.min_gain = 1.0

    def process(self, x: np.ndarray) -> np.ndarray:
        n, L = x.shape[1], self.L
        P = np.concatenate([self.tail_x, x], axis=1)  # [2, L + n]
        peak = np.abs(x).max(0)
        req_new = np.minimum(1.0, self.ceil / np.maximum(peak, 1e-12))
        req = np.concatenate([self.tail_req, req_new])  # aligned with P
        # g_min[k] = min(req[k : k + L]) for k = 0..n-1
        from numpy.lib.stride_tricks import sliding_window_view
        gmin = sliding_window_view(req, L)[:n].min(1)
        g_all = np.concatenate([self.tail_gmin, gmin])
        c = np.concatenate([[0.0], np.cumsum(g_all)])
        box = (c[L:] - c[:-L]) / L  # mean of the last L g_min values, length n
        slow, self.zi = lfilter(self.rb, self.ra, box, zi=self.zi)
        g = np.minimum(box, slow)
        y = P[:, :n] * g
        over = np.abs(y) > self.ceil
        if over.any():
            # g == required gain lands exactly on the ceiling, give or take 1e-14:
            # count only real misses.
            self.clipped += int((np.abs(y) > self.ceil * (1 + 1e-9)).sum())
            y = np.clip(y, -self.ceil, self.ceil)
        self.min_gain = min(self.min_gain, float(g.min()))
        self.tail_x = P[:, n:]
        self.tail_req = req[n:]
        self.tail_gmin = g_all[-(L - 1):]
        return y


# ----------------------------------------------------------------- engine
class Engine:
    meter_names = ("chord", "noise", "accent", "drones", "echo", "reverb", "out_rms", "out_peak")

    def __init__(self, cfg: dict, n_bands: int, sr: int | None = None, block: int | None = None, meter: bool = False):
        self.cfg = cfg
        self.sr = int(sr or cfg["synth"]["sample_rate"])
        self.block = int(block or cfg["synth"]["block"])
        self.en = cfg["enable"]
        self.n_bands = n_bands
        self.chord = ChordVoices(cfg, self.sr)
        self.drones = Drones(cfg, n_bands, self.sr)
        self.delay = PingPong(cfg, self.sr, self.block)
        self.reverb = FDNReverb(cfg, self.sr, self.block)
        self.limiter = Limiter(cfg, self.sr)
        self.rng = np.random.default_rng(int(cfg["synth"]["seed"]))
        t = cfg["timbre"]
        self.nb, self.na = _bandpass(float(t["noise_hz"]), float(t["noise_q"]), self.sr)
        self.nzi = np.zeros((2, 2))
        self.oneshots: list[list] = []  # [start offset in samples (<= 0 once playing), stereo wave]
        self.meter = meter
        self.meters: list[tuple] = []
        self.accent_cache: dict[float, np.ndarray] = {}
        self.ending = False  # after the last token: drones and noise fade out
        self.fade = 1.0
        self.fade_tau = float(cfg["master"]["end_fade_s"]) * self.sr
        self.fadein_tau = 0.05 * self.sr  # live: the next prompt brings them back

    # ---------------------------------------------------------- events
    def token(self, rec: dict, ctrl: dict, is_prompt: bool = False, gain: float = 1.0) -> dict:
        """A token onset: new chord notes, maybe an accent. `ctrl` holds this
        token's (unsmoothed) control values. Returns what it played:
        {"notes": [(midi, amp, pan)], "accent": (midi, level) or None,
        "melody": the chosen token's note}."""
        cfg, c = self.cfg, self.cfg["chord"]
        self.chord.release()
        pb = cfg["playback"]
        ids, ps = list(rec["topk"]["ids"]), list(rec["topk"]["p"])
        if rec["id"] not in ids:
            ids.append(rec["id"])
            ps.append(rec["p"])
        if not self.en["chord"] or (is_prompt and not pb["prompt_chord"]):
            ids, ps = [rec["id"]], [1.0]
        w = np.maximum(np.array(ps, float), 1e-6) ** float(c["prob_gamma"])
        w[ids.index(rec["id"])] *= float(c["chosen_boost"])
        w /= np.sqrt((w ** 2).sum())

        drift = float(ctrl.get("drift", 0.0)) if self.en["drift"] else 0.0
        dc = cfg["drift"]
        thr = float(dc["pan_threshold"])
        jump = max(0.0, (drift - thr) / (1.0 - thr)) ** float(dc["pan_curve"])
        pan0 = token_side(rec["id"]) * float(dc["pan_width"]) * jump
        spread = float(c["pan_spread"])
        k = len(ids)
        g = db(c["gain_db"]) * gain
        half = max(1, k // 2)
        played = {"notes": [], "accent": None, "melody": token_note(rec["id"], cfg)}
        for r, (tid, wi) in enumerate(zip(ids, w)):
            # rank 0 at the token's pan, then alternately right/left, widening
            off = spread * ((r + 1) // 2) / half * (1.0 if r % 2 else -1.0)
            note = token_note(tid, cfg)
            self.chord.add(float(midi_hz(note)), g * wi, pan0 + off)
            played["notes"].append((note, float(g * wi), float(pan0 + off)))

        acc = float(ctrl.get("accent", 0.0))
        if self.en["accent"] and acc > 0 and (not is_prompt or pb["prompt_accents"]):
            note = token_note(rec["id"], cfg) + 12.0 * float(cfg["accent"]["octave"])
            wave = self._accent_wave(note) * (db(cfg["accent"]["gain_db"]) * acc * gain)
            gl, gr = _pan_gains(pan0)
            self.oneshots.append([0, np.stack([gl * wave, gr * wave])])
            played["accent"] = (note, acc * gain)
        return played

    def release(self, final: bool = False) -> None:
        """Release the held chord. final=True: the piece is over, so the
        drones and noise fade out too (echo and reverb ring on)."""
        self.chord.release()
        self.ending = self.ending or final

    def resume(self) -> None:
        """Live mode, a new prompt after an ending: drones and noise fade back in."""
        self.ending = False

    def warm(self) -> None:
        """Live mode, before playing: precompute what would be slow in the callback (nothing here)."""

    def _accent_wave(self, note: float) -> np.ndarray:
        if note in self.accent_cache:
            return self.accent_cache[note]
        a, sr = self.cfg["accent"], self.sr
        f = float(midi_hz(note))
        dur = 4 * max(a["decays_ms"]) / 1000
        t = np.arange(int(dur * sr)) / sr
        y = np.zeros_like(t)
        for ratio, amp, dec in zip(a["ratios"], a["amps"], a["decays_ms"]):
            if f * ratio < 0.45 * sr:
                y += amp * np.sin(TWO_PI * f * ratio * t) * np.exp(-t / (dec / 1000))
        nclick = int(a["click_ms"] * sr / 1000)
        click = np.random.default_rng(int(note * 100)).standard_normal(nclick) * np.hanning(nclick)
        y[:nclick] += float(a["click_gain"]) * np.diff(np.concatenate([[0.0], click]))  # highpassed click
        y *= np.minimum(1.0, t / 0.001)  # 1 ms fade in
        y /= np.abs(y).max()
        self.accent_cache[note] = y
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
        """One block. ctrl maps control names to (value at block start, at end)."""
        cfg = self.cfg
        t, e_cfg = cfg["timbre"], cfg["echo"]

        def c(name, default=0.0):
            return ctrl.get(name, (default, default))

        if self.en["timbre"]:
            e0, e1 = (float(np.clip(v, 0, 1)) ** float(t["curve"]) for v in c("entropy"))
        else:
            e0 = e1 = 0.0
        chord = self.chord.process(n, e0, e1)

        en = np.linspace(e0, e1, n, endpoint=False) ** float(t["noise_curve"])
        white = self.rng.standard_normal((2, n))
        noise, self.nzi = lfilter(self.nb, self.na, white, axis=1, zi=self.nzi)
        noise *= db(t["noise_gain_db"]) * en * 3.0  # x3: the band-pass keeps ~1/9 of white noise power

        accent = self._oneshots(n)

        if self.en["drones"]:
            a0 = np.array([c(f"band{b}", 0.5)[0] for b in range(self.n_bands)])
            a1 = np.array([c(f"band{b}", 0.5)[1] for b in range(self.n_bands)])
            d0, d1 = c("drift") if self.en["drift"] else (0.0, 0.0)
            drones = self.drones.process(n, a0, a1, d0, d1)
        else:
            drones = np.zeros((2, n))

        # The end fade (and live mode's fade back in), before the drones
        # reach the reverb: faded after it, the reverb went on being fed and
        # left a faint wash after the final release that never stopped.
        if self.ending or self.fade < 1.0:
            target, tau = (0.0, self.fade_tau) if self.ending else (1.0, self.fadein_tau)
            f1 = target + (self.fade - target) * math.exp(-n / tau)
            if not self.ending and f1 > 0.9999:
                f1 = 1.0
            ramp = np.linspace(self.fade, f1, n, endpoint=False)
            self.fade = f1
            noise = noise * ramp
            drones = drones * ramp

        if self.en["echo"]:
            r0, r1 = (float(np.clip(v, 0, 1)) for v in c("reach"))
            ra = float(np.clip(c("reach_abs")[1], 0, 1))
            fa = float(e_cfg["delay_from_abs"])
            dpos = fa * ra + (1 - fa) * r1
            dtime = (e_cfg["delay_min_ms"] + (e_cfg["delay_max_ms"] - e_cfg["delay_min_ms"]) * dpos) / 1000
            fbk = lambda r: e_cfg["feedback_min"] + (e_cfg["feedback_max"] - e_cfg["feedback_min"]) * r
            send = float(e_cfg["send_max"]) * np.linspace(r0, r1, n, endpoint=False) ** float(e_cfg["send_curve"])
            src = chord + accent
            echo = self.delay.process(src * send, dtime, fbk(r0), fbk(r1))
            rsend = e_cfg["reverb_send_min"] + (e_cfg["reverb_send_max"] - e_cfg["reverb_send_min"]) * np.linspace(r0, r1, n, endpoint=False)
            verb = self.reverb.process(src * rsend + 0.4 * echo + 0.15 * drones)
            wet = db(e_cfg["wet_gain_db"]) * (echo + verb)
        else:
            echo = verb = wet = np.zeros((2, n))

        mix = (chord + noise + accent + drones + wet) * db(cfg["master"]["gain_db"])
        out = self.limiter.process(mix)
        if self.meter:
            rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
            self.meters.append((rms(chord), rms(noise), rms(accent), rms(drones), rms(echo), rms(verb),
                                rms(out), float(np.abs(out).max())))
        return out.T  # [n, 2]


METER_NAMES = Engine.meter_names


def make_engine(cfg: dict, n_bands: int, meter: bool = False):
    """The engine [synth].engine names: "readout" (Engine) or "ambient"."""
    kind = cfg["synth"].get("engine", "readout")
    if kind == "readout":
        return Engine(cfg, n_bands, meter=meter)
    if kind == "ambient":
        from .ambient import AmbientEngine
        return AmbientEngine(cfg, n_bands, meter=meter)
    raise ValueError(f"[synth].engine must be readout or ambient, not {kind!r}")


# ----------------------------------------------------------------- player
class Player:
    """The Engine plus a schedule. Token events and control values carry
    playback times (seconds from the first block); `block()` applies what is
    due and renders the next block. render_trace schedules a whole trace up
    front, live mode schedules tokens as they arrive: same code, same sound.

    Timing: a token lands at the start of the block that contains its onset
    (a 5.3 ms grid); its control values take effect at the exact onset. A
    release lands on the first block starting at or after its time.

    `controls` names the smoothed controls (every Normalizer output but
    accent). They all exist from the start at [smoothing].start_value, so
    nothing jumps when the first token arrives."""

    def __init__(self, cfg: dict, n_bands: int, controls, meter: bool = False, history: bool = False):
        from .features import ControlTrack, smoothing_for

        self.cfg = cfg
        self.eng = make_engine(cfg, n_bands, meter=meter)
        self.sr, self.N = self.eng.sr, self.eng.block
        self.n = 0  # blocks rendered
        self.events: deque = deque()  # (time, kind, payload), in time order
        self.y0 = float(cfg["smoothing"].get("start_value", 0.0))
        self.tracks = {k: ControlTrack(*smoothing_for(k, cfg), y0=self.y0) for k in controls if k != "accent"}
        self.history: list | None = [] if history else None
        self.ctrl: dict[str, float] = {}  # smoothed controls at the end of the last block
        self.on_event = None  # live mode: f(kind, payload) when an event is applied

    @property
    def t(self) -> float:
        """Time of the next block to render."""
        return self.n * self.N / self.sr

    def token(self, at: float, rec: dict, ctrl: dict) -> None:
        """Schedule a token; `ctrl` is its normalized controls (Normalizer)."""
        for name, v in ctrl.items():
            if name != "accent":
                self.tracks[name].push(at, v)
        is_prompt = rec["phase"] == "prompt"
        gain = float(self.cfg["playback"]["prompt_gain"]) if is_prompt else 1.0
        self.events.append((float(at), "token", (rec, ctrl, is_prompt, gain)))

    def release(self, at: float, final: bool = True) -> None:
        self.events.append((float(at), "release", final))

    def resume(self, at: float) -> None:
        self.events.append((float(at), "resume", None))

    def stop(self, at: float) -> None:
        """Drop everything scheduled at or after `at` (live mode: Ctrl-C)."""
        while self.events and self.events[-1][0] >= at:
            self.events.pop()
        for tr in self.tracks.values():
            tr.clear(after=at)

    def block(self) -> np.ndarray:
        t0, t1 = self.n * self.N / self.sr, (self.n + 1) * self.N / self.sr
        while self.events:
            at, kind, p = self.events[0]
            if (at > t0) if kind == "release" else (at >= t1):
                break
            self.events.popleft()
            if kind == "token":
                played = self.eng.token(*p)
                if self.on_event:
                    self.on_event("token", (p[0], p[1], played))
            elif kind == "release":
                self.eng.release(final=p)
                if self.on_event:
                    self.on_event("release", p)
            else:
                self.eng.resume()
        c0 = {k: tr(t0) for k, tr in self.tracks.items()}
        c1 = {k: tr(t1) for k, tr in self.tracks.items()}
        if self.history is not None:
            self.history.append(c0)
        self.ctrl = c1
        self.n += 1
        return self.eng.process(self.N, {k: (c0[k], c1[k]) for k in c0})

    def history_arrays(self) -> dict[str, np.ndarray]:
        """Smoothed controls at every block edge (needs history=True)."""
        rows = self.history + [self.ctrl]
        return {k: np.array([r[k] for r in rows]) for k in self.tracks}


# ---------------------------------------------------------------- offline
def render_trace(trace: dict, cfg: dict, cal=None, mode: str = "clock", meter: bool = True) -> tuple[np.ndarray, dict]:
    """Trace -> (audio [N, 2] float, info). info holds the per-token normalized
    controls, onsets, block times and the smoothed controls at block edges.
    mode: the timing, see features.token_onsets (clock, real, played)."""
    from . import config
    from .bands import layer_bands
    from .features import Calibration, Normalizer, playback_rate, token_onsets

    h, recs = trace["header"], trace["records"]
    cal = cal or Calibration.load(h["model"], variant=config.calibration_variant(h.get("variant"), cfg))
    n_bands = len(layer_bands(cfg, h["n_layers"]))
    norm = Normalizer(cal, cfg, h["n_layers"])(recs, h)
    onsets = token_onsets(recs, cfg, mode)
    pl = Player(cfg, n_bands, norm.keys(), meter=meter, history=True)
    where = {id(r): j for j, r in enumerate(recs)}
    played: list[tuple[int, dict]] = []  # (record index, what the engine played), in play order
    pl.on_event = lambda kind, p: played.append((where[id(p[0])], p[2])) if kind == "token" else None
    for i in np.argsort(onsets, kind="stable"):
        if np.isfinite(onsets[i]):
            pl.token(onsets[i], recs[i], {k: v[i] for k, v in norm.items()})
    end_notes = float(np.nanmax(onsets)) + 1.0 / playback_rate(cfg)
    if mode == "played":  # when live mode released the last chord
        end_notes = float(((trace.get("end") or {}).get("play") or {}).get("release", end_notes))
    pl.release(end_notes, final=True)
    sr, N = pl.sr, pl.N
    n_blocks = int(math.ceil((end_notes + float(cfg["playback"]["tail_s"])) * sr / N))
    out = np.concatenate([pl.block() for _ in range(n_blocks)])
    fade = min(len(out), int(0.05 * sr))  # last 50 ms: never end on a step
    out[-fade:] *= np.linspace(1.0, 0.0, fade)[:, None]
    eng = pl.eng
    info = {"norm": norm, "onsets": onsets, "block_t": np.arange(n_blocks + 1) * N / sr,
            "controls": pl.history_arrays(), "sr": sr,
            "meters": np.array(eng.meters) if meter else None, "meter_names": eng.meter_names,
            "played": played, "limiter_min_gain": eng.limiter.min_gain,
            "limiter_clipped": eng.limiter.clipped, "prompt_accents": bool(cfg["playback"]["prompt_accents"])}
    return out, info


def write_wav(path, audio: np.ndarray, sr: int) -> None:
    """16-bit PCM with TPDF dither."""
    from scipy.io import wavfile

    rng = np.random.default_rng(0)
    dither = (rng.random(audio.shape) - rng.random(audio.shape)) / 32768.0
    pcm = np.clip(np.round((audio + dither) * 32767.0), -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def audio_report(audio: np.ndarray, sr: int) -> dict:
    """Peak, 4x-oversampled true peak, RMS, and the longest stretch of
    near-silence (-60 dBFS RMS over 100 ms windows) before the tail."""
    from scipy.signal import resample_poly

    peak = float(np.abs(audio).max())
    tp = float(np.abs(resample_poly(audio, 4, 1, axis=0)).max())
    w = int(0.1 * sr)
    nw = len(audio) // w
    rms_w = np.sqrt((audio[:nw * w].reshape(nw, w, 2) ** 2).mean((1, 2)))
    silent = rms_w < db(-60)
    return {
        "peak_dbfs": 20 * math.log10(max(peak, 1e-12)),
        "true_peak_dbfs": 20 * math.log10(max(tp, 1e-12)),
        "rms_dbfs": 20 * math.log10(max(float(np.sqrt((audio ** 2).mean())), 1e-12)),
        "silent_windows": int(silent.sum()),
        "windows": int(nw),
        "rms_windows_dbfs": 20 * np.log10(np.maximum(rms_w, 1e-12)),
    }
