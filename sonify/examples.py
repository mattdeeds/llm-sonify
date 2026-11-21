"""The contrast set: prompts that should sound clearly different.

`sonify examples` captures each, renders a WAV and a PNG into examples/,
and writes a comparison table (examples/summary.md) of the controls and
the audio measurements that should separate them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CONTRAST = {
    "confident": "The capital of France is",
    "madeup": "The winner of the 1987 Nobel Prize in Underwater Basket Weaving was",
    "recall": ("Our new neighbour introduced herself as Theodora Vance. She had moved from a small town in the "
               "north, where she had worked for many years as a ferry captain. She told us about storms on the "
               "lake, the old engine she repaired herself, and the passengers who rode with her every morning. "
               "She liked to garden, and within a week the front yard was full of tomatoes and sunflowers. One "
               "evening, my sister asked me what our neighbour's name was. I told her it was"),
    "code": "def fibonacci(n):",
    "french": "English: The weather is beautiful today, so we are going to the beach.\nFrench:",
    # Should go on to "life is but a dream"; Qwen3-0.6B gets stuck on ", merrily".
    "loop": "Row, row, row your boat, gently down the stream. Merrily, merrily, merrily, merrily,",
}


def measure(trace: dict, audio: np.ndarray, info: dict) -> dict:
    """Numbers that should separate the prompts, over the generated tokens."""
    from scipy.signal import spectrogram

    from .synth import audio_report

    recs, norm, on, sr = trace["records"], info["norm"], info["onsets"], info["sr"]
    g = np.array([r["phase"] == "gen" for r in recs])
    t0 = float(np.nanmin(on[g]))
    t1 = float(np.nanmax(on[g])) + 0.25
    rep = audio_report(audio, sr)
    # spectral flatness of the output over the generated section (0 = tonal, 1 = noise)
    seg = audio[int(t0 * sr):int(t1 * sr)].mean(1)
    _, _, S = spectrogram(seg, fs=sr, nperseg=2048, noverlap=1024)
    S = S[(np.arange(S.shape[0]) > 2)] + 1e-14
    flat = float(np.mean(np.exp(np.log(S).mean(0)) / S.mean(0)))
    M = info["meters"]
    tb = info["block_t"][:len(M)]
    sel = (tb >= t0) & (tb <= t1)
    bus_db = {name: float(20 * np.log10(np.sqrt(np.mean(M[sel, j] ** 2)) + 1e-9))
              for j, name in enumerate(("chord", "noise", "accent", "drones", "echo", "reverb"))}
    w = int(0.1 * sr)
    win_t = (np.arange(rep["windows"]) + 0.5) * w / sr
    in_gen = (win_t >= t0) & (win_t <= t1)
    n_bands = sum(k.startswith("band") for k in norm)
    out = {
        "n_gen": int(g.sum()),
        "text": trace["end"]["text"],
        "entropy_nats": float(np.mean([r["entropy"] for r, gg in zip(recs, g) if gg])),
        "entropy_ctl": float(norm["entropy"][g].mean()),
        "uncertain_frac": float((norm["entropy"][g] > 0.7).mean()),
        "accents": int((norm["accent"][g] > 0).sum()),
        "reach_ctl": float(norm["reach"][g].mean()) if "reach" in norm else math.nan,
        "reach_hi_frac": float((norm["reach"][g] > 0.8).mean()) if "reach" in norm else math.nan,
        "drift_ctl": float(norm["drift"][g].mean()),
        "drift_p90": float(np.percentile(norm["drift"][g], 90)),
        "bands": [float(norm[f"band{b}"][g].mean()) for b in range(n_bands)],
        "flatness": flat,
        "bus_db": bus_db,
        "peak_dbfs": rep["peak_dbfs"],
        "true_peak_dbfs": rep["true_peak_dbfs"],
        "rms_dbfs": rep["rms_dbfs"],
        "silent_in_gen": int((np.asarray(rep["rms_windows_dbfs"]) < -60)[in_gen].sum()),
        "limiter_min_gain_db": 20 * math.log10(max(info["limiter_min_gain"], 1e-9)),
        "limiter_clipped": info["limiter_clipped"],
        "duration_s": len(audio) / sr,
    }
    return out


def summary_table(rows: dict[str, dict]) -> str:
    cols = [
        ("H nats", lambda m: f"{m['entropy_nats']:.2f}"),
        ("H ctl", lambda m: f"{m['entropy_ctl']:.2f}"),
        ("unsure", lambda m: f"{m['uncertain_frac']:.0%}"),
        ("accents", lambda m: str(m["accents"])),
        ("reach", lambda m: f"{m['reach_ctl']:.2f}"),
        ("reach>0.8", lambda m: f"{m['reach_hi_frac']:.0%}"),
        ("drift", lambda m: f"{m['drift_ctl']:.2f}"),
        ("bands", lambda m: " ".join(f"{b:.2f}" for b in m["bands"])),
        ("flatness", lambda m: f"{m['flatness']:.3f}"),
        ("noise dB", lambda m: f"{m['bus_db']['noise']:.1f}"),
        ("echo dB", lambda m: f"{m['bus_db']['echo']:.1f}"),
        ("peak", lambda m: f"{m['peak_dbfs']:.2f}"),
        ("true pk", lambda m: f"{m['true_peak_dbfs']:.2f}"),
        ("RMS", lambda m: f"{m['rms_dbfs']:.1f}"),
        ("silent", lambda m: str(m["silent_in_gen"])),
        ("lim dB", lambda m: f"{m['limiter_min_gain_db']:.1f}"),
    ]
    head = "| prompt | " + " | ".join(c for c, _ in cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    lines = [head, sep]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(f(m) for _, f in cols) + " |")
    lines.append("")
    for name, m in rows.items():
        lines.append(f"- **{name}** ({m['n_gen']} tokens, {m['duration_s']:.1f} s): "
                     f"`{CONTRAST[name][-60:]!r}` -> `{m['text'][:120]!r}`")
    return "\n".join(lines)


def run(cfg: dict, out_dir: Path, names: list[str] | None = None, log=print) -> dict:
    from .capture import Capturer, save_trace
    from .features import Calibration
    from .plot import plot_render
    from .synth import render_trace, write_wav

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = Capturer(cfg)
    cal = Calibration.load(cfg["model"]["id"])
    rows = {}
    for name in names or CONTRAST:
        trace = cap.run(CONTRAST[name])
        save_trace(trace, out_dir / f"{name}.jsonl")
        audio, info = render_trace(trace, cfg, cal)
        write_wav(out_dir / f"{name}.wav", audio, info["sr"])
        plot_render(trace, audio, info, out_dir / f"{name}.png")
        rows[name] = measure(trace, audio, info)
        m = rows[name]
        log(f"  {name:10} {m['n_gen']:3} tok  H {m['entropy_ctl']:.2f}  reach {m['reach_ctl']:.2f}  "
            f"accents {m['accents']:2}  peak {m['peak_dbfs']:.2f} dBFS  {m['text'][:50]!r}")
    (out_dir / "summary.md").write_text(summary_table(rows) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return rows
