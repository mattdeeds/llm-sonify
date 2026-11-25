"""Calibration: run varied prompts, keep every generated token's features.

The normalizer later compares each signal against this population: per-layer
medians and IQRs, the reach-vs-context-length trend, and each control's CDF.
Raw per-token arrays are saved (not just summary stats) so the layer bands
can be changed in mapping.toml without recalibrating.

Writes calibration/<model>.npz (arrays), .json (summary), .png (plots).
None of the contrast prompts are in this set.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import DEFAULT_CALIBRATION, variant
from .features import PER_LAYER, SCALARS, Calibration, calibration_base, pre_signals, trace_arrays

PROMPTS = [
    "Once upon a time, in a village at the edge of a great forest, there lived",
    "Photosynthesis is the process by which plants",
    "function debounce(fn, delay) {\n",
    "SELECT customers.name, COUNT(orders.id) AS n_orders\nFROM customers\n",
    "To solve the equation 3x + 7 = 22, we first",
    '"Where were you last night?" asked the detective.\n"I was at home," replied',
    "Things to pack for a camping trip:\n1. Tent\n2.",
    "Ingredients:\n- 2 cups flour\n- 1 cup sugar\n",
    "There are many reasons why cities should invest in public transport. First,",
    "Roses are red,\nViolets are blue,\n",
    "Am Morgen ging ich in den Park und",
    "La ciudad de Barcelona es famosa por",
    "今天天气很好，我们一起去",
    "To install the package, run the following command:\n\n",
    "Question: Why is the sky blue?\nAnswer:",
    "Write a short email to your manager asking for a day off.\n\nSubject:",
    "Blorf the quizzle, snarp the wib, and then the",
    "This Agreement shall be governed by and construed in accordance with",
    '{"name": "Alice", "age": 30, "skills": [',
    "2, 4, 8, 16, 32,",
    # Longer contexts, so the reach trend is fitted beyond ~100 tokens.
    ("The expedition left the harbour at dawn. Captain Okafor had planned the route for months, "
     "studying old charts and the logbooks of earlier voyages. The crew numbered twelve: two "
     "navigators, a cook, a doctor, and eight sailors who had crossed these waters before. On the "
     "third day the wind dropped and the sea turned flat and grey. The doctor, a quiet man named "
     "Lindqvist, began to keep a diary. His first entry read:"),
    ("Release notes, version 4.2\n\n- Fixed a crash when opening files larger than 2 GB.\n- The "
     "search panel now remembers the last query.\n- Improved startup time on older machines by "
     "loading plugins lazily.\n- Dark mode now applies to the settings window.\n- Removed the "
     "deprecated export-to-XML option; use JSON export instead.\n\nKnown issues:\n-"),
]


def run(cfg: dict, out_dir: Path = DEFAULT_CALIBRATION, capturer=None, log=print) -> Path:
    from .capture import make_capturer

    cap = capturer or make_capturer(cfg)
    ccfg = cfg["calibration"]
    rows: list[dict] = []
    which: list[int] = []
    sampled: list[int] = []
    t0 = time.time()
    for dec in ccfg["decodings"]:
        cap.cfg["capture"]["decoding"] = dec
        for pi, prompt in enumerate(PROMPTS):
            tr = cap.run(prompt, max_new_tokens=int(ccfg["max_new_tokens"]), include_prompt=False)
            rows.extend(tr["records"])
            which.extend([pi] * len(tr["records"]))
            sampled.extend([int(dec == "sample")] * len(tr["records"]))
            log(f"  [{dec:6}] {pi:2} {len(tr['records']):3} tok  {tr['end']['text'][:60]!r}")
    cap.cfg["capture"]["decoding"] = cfg["capture"]["decoding"]

    A = trace_arrays(rows)
    A["prompt_index"] = np.array(which, float)
    A["sampled"] = np.array(sampled, float)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = calibration_base(cfg["model"]["id"], variant(cfg), out_dir)
    np.savez_compressed(Path(f"{base}.npz"), **{k: v.astype(np.float32) for k, v in A.items()})

    meta = {
        "model": cfg["model"]["id"],
        "variant": variant(cfg),
        "n_layers": cap.n_layers,
        "n_records": len(rows),
        "massive_dims": cap.massive_dims,
        "decodings": ccfg["decodings"],
        "max_new_tokens": ccfg["max_new_tokens"],
        "prompts": PROMPTS,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
    }
    Path(f"{base}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    cal = Calibration.load(cfg["model"]["id"], out_dir, variant(cfg))
    meta["summary"] = summarize(cal)
    Path(f"{base}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    plot(cal, cfg, Path(f"{base}.png"))
    return base


def summarize(cal: Calibration) -> dict:
    d = cal.data
    pct = [5, 25, 50, 75, 95]
    s: dict = {"scalars": {k: dict(zip(map(str, pct), np.percentile(d[k], pct).round(4).tolist()))
                           for k in SCALARS if k in d}}
    for k in PER_LAYER:
        if k in d:
            med, iqr = cal.layer_stats(k)
            s[k] = {"median": med.round(4).tolist(), "iqr": iqr.round(4).tolist()}
    for k in ("attn_reach", "attn_reach_max"):
        if k in d:
            a, b, sc = cal.reach_trend(k)
            s[k + "_trend"] = {"a": a.round(4).tolist(), "b": b.round(4).tolist(), "resid_iqr": sc.round(4).tolist()}
    return s


def plot(cal: Calibration, cfg: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, L = cal.data, cal.meta["n_layers"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    x = np.arange(L)

    for key, lab in (("layer_delta", "massive dims excluded"), ("layer_delta_full", "all dims")):
        med, iqr = cal.layer_stats(key)
        ax[0, 0].plot(x, med, marker="o", ms=3, label=f"median, {lab}")
        ax[0, 0].fill_between(x, med - iqr / 2, med + iqr / 2, alpha=0.2)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set(title="Per-layer update norm |h[l+1] - h[l]|", xlabel="layer")
    ax[0, 0].legend(fontsize=8)

    src = cfg["features"]["reach_source"]
    a, b, _ = cal.reach_trend(src)
    lp = np.log1p(d["pos"])
    xs = np.linspace(lp.min(), lp.max(), 50)
    for l, c in zip((2, 10, 18, 26), ("C0", "C1", "C2", "C3")):
        ax[0, 1].scatter(np.expm1(lp), d[src][:, l], s=2, alpha=0.25, color=c)
        ax[0, 1].plot(np.expm1(xs), np.expm1(a[l] + b[l] * xs), color=c, label=f"layer {l}: slope {b[l]:.2f}")
    ax[0, 1].set(xscale="log", yscale="log", title=f"{src} vs position, with the fitted trend",
                 xlabel="query position (tokens)", ylabel="tokens back")
    ax[0, 1].legend(fontsize=8)

    pre = pre_signals(d, cal, cfg, L)
    raw_r = np.log1p(d[src].mean(1))
    ax[1, 0].scatter(d["pos"], raw_r, s=2, alpha=0.3, label="log1p(raw reach)")
    ax[1, 0].scatter(d["pos"], pre["reach"], s=2, alpha=0.3, label="detrended reach (z)")
    ax[1, 0].set(title="Reach before and after detrending", xlabel="query position")
    ax[1, 0].legend(fontsize=8, markerscale=4)

    names = ["entropy", "surprisal", "drift", "reach", "reach_abs"] + [k for k in pre if k.startswith("band")]
    ax[1, 1].boxplot([pre[k] if k not in ("entropy", "surprisal", "drift", "reach_abs") else
                      (pre[k] - np.median(pre[k])) / (np.subtract(*np.percentile(pre[k], [75, 25])) + 1e-9)
                      for k in names], tick_labels=names, showfliers=False)
    ax[1, 1].set(title="Pre-CDF signals on the calibration set (robust z)")
    ax[1, 1].tick_params(axis="x", rotation=45)
    fig.suptitle(f"Calibration: {cal.meta['model']}, {cal.meta['n_records']} generated tokens, "
                 f"massive dims {cal.meta['massive_dims']}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
