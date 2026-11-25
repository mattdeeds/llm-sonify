"""Raw trace -> control signals in [0, 1] -> smoothed control tracks.

Three stages:

1. `pre_signals`: per token, one number per signal, on a scale that is
   comparable across layers and context lengths. Per-layer features are
   robust z-scores against calibration (median/IQR per layer), averaged over
   a layer band. Attention reach is detrended against context length first
   (raw reach grows with position).
2. `Normalizer`: maps each pre-signal through its calibration CDF, so 0.5 is
   "typical text" and 0/1 are the calibration extremes. Mid-rank CDF, so ties
   (attn_far is often exactly 0) land in the middle of their step.
3. `ControlTrack`: per-token values stamped with playback times, smoothed
   with separate attack and release times (an asymmetric one-pole, evaluated
   in closed form so it is exact at any control rate). It streams: values
   are pushed in time order and read at non-decreasing times, so offline
   rendering and live playback share it (synth.Player).
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bands import layer_bands
from .config import DEFAULT_CALIBRATION, model_slug

SCALARS = ("entropy", "surprisal", "p", "drift", "drift_pre", "drift_ctx", "pos")
PER_LAYER = ("layer_delta", "layer_delta_full", "layer_rel", "attn_reach",
             "attn_reach_max", "attn_far", "attn_entropy", "attn_sink")


def trace_arrays(records: list[dict]) -> dict[str, np.ndarray]:
    """Records -> {name: [T] or [T, L] float arrays}."""
    out = {k: np.array([r[k] for r in records], float) for k in SCALARS}
    for k in PER_LAYER:
        if k in records[0]:
            out[k] = np.array([r[k] for r in records], float)
    return out


# ------------------------------------------------------------- calibration
def calibration_base(model_id: str, variant: str | None = None, directory: Path = DEFAULT_CALIBRATION) -> Path:
    """calibration/<model>[.<variant>] (+ .npz / .json / .png)."""
    return Path(directory) / (model_slug(model_id) + (f".{variant}" if variant else ""))


@dataclass
class Calibration:
    """Per-token feature arrays from the calibration run, plus derived stats."""
    data: dict[str, np.ndarray]
    meta: dict
    _cache: dict = field(default_factory=dict, repr=False)  # live mode normalizes token by token

    @classmethod
    def load(cls, model_id: str, directory: Path = DEFAULT_CALIBRATION, variant: str | None = None) -> "Calibration":
        base = calibration_base(model_id, variant, directory)
        npz = Path(f"{base}.npz")
        if not npz.exists():
            flag = f" --onnx {variant.removeprefix('onnx-')}" if variant else ""
            raise FileNotFoundError(f"no calibration for {model_id} {variant or ''} at {npz}; "
                                    f"run `sonify calibrate{flag}`")
        with np.load(npz) as z:
            data = {k: z[k] for k in z.files}
        meta = json.loads(Path(f"{base}.json").read_text())
        return cls(data, meta)

    def layer_stats(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Per-layer median and IQR (IQR floored so a flat layer can't blow up)."""
        if ("stats", key) not in self._cache:
            self._cache[("stats", key)] = self._layer_stats(key)
        return self._cache[("stats", key)]

    def _layer_stats(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        a = self.data[key]
        med = np.median(a, 0)
        q25, q75 = np.percentile(a, [25, 75], axis=0)
        iqr = np.maximum(q75 - q25, 1e-3 * np.maximum(np.abs(med), 1e-6))
        return med, iqr

    def reach_trend(self, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per layer, log1p(reach) ~ a + b * log1p(pos): a robust line fit
        (least squares, then refit without points beyond 3 MAD). Returns
        a, b and the IQR of the residuals."""
        if ("trend", key) not in self._cache:
            self._cache[("trend", key)] = self._reach_trend(key)
        return self._cache[("trend", key)]

    def _reach_trend(self, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_all = np.log1p(self.data[key])  # [N, L]
        x = np.log1p(self.data["pos"])
        L = y_all.shape[1]
        a, b, s = np.zeros(L), np.zeros(L), np.ones(L)
        X = np.stack([np.ones_like(x), x], 1)
        for l in range(L):
            y = y_all[:, l]
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            r = y - X @ coef
            mad = np.median(np.abs(r - np.median(r))) + 1e-9
            keep = np.abs(r - np.median(r)) < 3 * 1.4826 * mad
            coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
            r = y - X @ coef
            q25, q75 = np.percentile(r, [25, 75])
            a[l], b[l], s[l] = coef[0], coef[1], max(q75 - q25, 1e-3)
        return a, b, s


# ---------------------------------------------------------- pre-signals
def _band_means(z: np.ndarray, bands) -> list[np.ndarray]:
    return [z[:, a:b].mean(1) for a, b in bands]


def pre_signals(A: dict[str, np.ndarray], cal: Calibration, cfg: dict, n_layers: int) -> dict[str, np.ndarray]:
    """Per-token values, before the CDF. All arrays are [T]."""
    fc = cfg["features"]
    bands = layer_bands(cfg, n_layers)
    out: dict[str, np.ndarray] = {
        "entropy": A["entropy"],
        "surprisal": A["surprisal"],
        "drift": A[fc["drift_source"]],
    }

    med, iqr = cal.layer_stats("layer_delta")
    z = (A["layer_delta"] - med) / iqr
    for i, v in enumerate(_band_means(z, bands)):
        out[f"band{i}"] = v

    if "attn_reach" in A:
        src = fc["reach_source"]
        a, b, s = cal.reach_trend(src)
        zr = (np.log1p(A[src]) - (a + b * np.log1p(A["pos"])[:, None])) / s
        for i, v in enumerate(_band_means(zr, bands)):
            out[f"reach{i}"] = v
        lo, hi = fc["reach_depth"]
        layers = list(range(int(round(lo * n_layers)), int(round(hi * n_layers))))
        out["reach"] = zr[:, layers].mean(1)
        out["reach_abs"] = np.log1p(A[src][:, layers].mean(1))
        out["far"] = A["attn_far"].mean(1)
        med, iqr = cal.layer_stats("attn_entropy")
        ze = (A["attn_entropy"] - med) / iqr
        for i, v in enumerate(_band_means(ze, bands)):
            out[f"attn_ent{i}"] = v
    return out


# ----------------------------------------------------------- normalizing
class Normalizer:
    """Maps pre-signals into [0, 1] through their calibration CDFs."""

    def __init__(self, cal: Calibration, cfg: dict, n_layers: int):
        self.cal, self.cfg, self.n_layers = cal, cfg, n_layers
        ref = pre_signals(cal.data, cal, cfg, n_layers)
        self.ref = {k: np.sort(v) for k, v in ref.items()}

    def cdf(self, name: str, x: np.ndarray) -> np.ndarray:
        """Mid-rank empirical CDF, pinned to 0 at or below the calibration
        minimum and 1 at or above its maximum (attn_far is exactly 0 for a
        sixth of calibration tokens; "nothing far" should read as 0)."""
        r = self.ref[name]
        lo = np.searchsorted(r, x, "left")
        hi = np.searchsorted(r, x, "right")
        c = (lo + hi) / (2.0 * len(r))
        return np.where(x <= r[0], 0.0, np.where(x >= r[-1], 1.0, c))

    def __call__(self, records: list[dict], header: dict | None = None) -> dict[str, np.ndarray]:
        if header is not None and header.get("massive_dims") != self.cal.meta["massive_dims"]:
            import warnings
            warnings.warn(f"trace massive dims {header.get('massive_dims')} differ from calibration's "
                          f"{self.cal.meta['massive_dims']}; layer activity won't be comparable. Recapture.")
        A = trace_arrays(records)
        pre = pre_signals(A, self.cal, self.cfg, self.n_layers)
        out = {k: self.cdf(k, v) for k, v in pre.items()}
        thr = float(self.cfg["features"]["accent_threshold"])
        out["accent"] = np.clip((out["surprisal"] - thr) / (1.0 - thr), 0.0, 1.0)
        return out


# ------------------------------------------------------------- the clock
def playback_rate(cfg: dict) -> float:
    """Generated tokens per second on the playback clock."""
    pc = cfg["playback"]
    return float(pc["bpm"]) / 60.0 * float(pc["tokens_per_beat"]) if pc["bpm"] else float(pc["tokens_per_sec"])


def token_onsets(records: list[dict], cfg: dict, mode: str = "clock") -> np.ndarray:
    """Onset time in seconds of each record on the playback timeline.

    clock: prompt tokens share a `sweep_s` intro (or are skipped: onset NaN),
    generated tokens follow at the playback rate, with a rest after
    punctuation if [playback] asks for one. real: the capture
    timestamps. played: the times live mode played them at (`t_play`).
    """
    pc = cfg["playback"]
    if mode == "real":
        return np.array([r["t"] for r in records], float)
    if mode == "played":
        return np.array([r.get("t_play", np.nan) for r in records], float)
    if mode != "clock":
        raise ValueError(f"timing must be clock, real or played, not {mode!r}")
    n_prompt = sum(r["phase"] == "prompt" for r in records)
    t = np.full(len(records), np.nan)
    start = 0.0
    if pc["prompt"] == "sweep" and n_prompt:
        t[:n_prompt] = np.arange(n_prompt) * float(pc["sweep_s"]) / n_prompt
        start = float(pc["sweep_s"]) + float(pc["sweep_gap_s"])
    elif pc["prompt"] != "skip":
        raise ValueError(f"[playback].prompt must be sweep or skip, not {pc['prompt']!r}")
    # Each generated token lasts one token length, plus a rest after
    # punctuation ([playback].rest_*, in token lengths; 0 in the readout).
    from .phrasing import rest_tokens

    gen = records[n_prompt:]
    steps = np.concatenate([[0.0], np.cumsum([1.0 + rest_tokens(r["text"], pc) for r in gen[:-1]])])
    t[n_prompt:] = start + steps[:len(gen)] / playback_rate(cfg)
    return t


def smoothing_for(name: str, cfg: dict) -> tuple[float, float]:
    """(attack_s, release_s) for a signal: an exact [smoothing] key wins,
    then its family (band, reach, attn_ent: the name without the digit)."""
    sc = cfg["smoothing"]
    fam = name.rstrip("0123456789")
    d = sc.get(name) or sc.get(fam) or sc["default"]
    return float(d["attack_ms"]) / 1000.0, float(d["release_ms"]) / 1000.0


class ControlTrack:
    """A step function (value v[k] from time t[k]) through an asymmetric
    one-pole: rises with time constant `attack`, falls with `release`.

    Within one step the target is constant, so the filter output is exactly
    y = v + (y0 - v) * exp(-dt / tau), with tau fixed for the whole step
    (the output approaches the target without crossing it). That makes
    evaluation exact at any time resolution, offline or block by block.

    Streaming: `push` steps in time order (they may lie in the future) and
    read with `track(t)` at non-decreasing t. Before the first step it reads y0.
    """

    def __init__(self, attack: float, release: float, y0: float = 0.0):
        self.attack, self.release = max(attack, 1e-4), max(release, 1e-4)
        self.pending: deque[tuple[float, float]] = deque()
        self.t: float | None = None   # start of the current step
        self.v = 0.0                  # its target
        self.y = self.y0 = float(y0)  # output at self.t

    def push(self, t: float, v: float) -> None:
        self.pending.append((float(t), float(v)))

    def clear(self, after: float = -math.inf) -> None:
        """Drop pending steps at or after `after` (live mode: stop)."""
        while self.pending and self.pending[-1][0] >= after:
            self.pending.pop()

    def _seg(self, y0: float, v: float, dt: float) -> float:
        tau = self.attack if v > y0 else self.release
        return v + (y0 - v) * math.exp(-dt / tau)

    def __call__(self, t: float) -> float:
        while self.pending and self.pending[0][0] <= t:
            tk, vk = self.pending.popleft()
            if self.t is not None:
                self.y = self._seg(self.y, self.v, tk - self.t)
            self.t, self.v = tk, vk
        if self.t is None:
            return self.y0
        return self._seg(self.y, self.v, t - self.t)
