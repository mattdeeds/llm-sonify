"""How far a quantized graph moves what you hear (browser version, phase 1).

Each contrast example's saved PyTorch trace is replayed through the ONNX
graph with the same tokens (teacher-forced), so the differences are the
quantization's, not a different text. Per example:
  top-1, KL    next-token agreement with PyTorch over the generated tokens,
               and the mean KL(PyTorch || graph) in nats
  controls     mean |difference| of the normalized controls in [0, 1]; the
               graph's side against the calibration mapping.toml picks
               ([model].onnx_calibration: PyTorch's by default)
  ambient      share of generated tokens where the ambient engine plays the
               same melody note and chord, and how many quotes match
  free         greedy without forcing: the first generated token that differs

    python -m sonify.onnx_compare q4 [q8 ...]      -> examples/onnx-<q>/compare.md
    python -m sonify.onnx_compare --file x.onnx    screen another quantization
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import config
from .capture import Capturer, load_trace
from .examples import CONTRAST
from .features import Calibration, Normalizer

CONTROLS = ("entropy", "surprisal", "drift", "band0", "band1", "band2", "band3", "reach", "far", "attn_ent")


def _logp_all(cap: Capturer, ids: list[int]) -> torch.Tensor:
    """One teacher-forced pass over the whole sequence: logp [N, V]."""
    cap._past = None
    return cap._step(torch.tensor(ids), torch.arange(len(ids)))["logp"].float()


def _controls(trace: dict, cal: Calibration, cfg: dict) -> dict[str, np.ndarray]:
    h = trace["header"]
    with np.errstate(all="ignore"):
        n = Normalizer(cal, cfg, h["n_layers"])(trace["records"])
    n["attn_ent"] = np.mean([n[k] for k in n if k.startswith("attn_ent")], axis=0)
    return n


def _ambient(trace: dict, cal: Calibration) -> list[dict]:
    from .synth import render_trace
    cfg = config.load(style="ambient")
    _, info = render_trace(trace, cfg, cal, meter=False)
    return info["played"]


def compare_example(name: str, ref: dict, cap: Capturer, torch_cap: Capturer, cals: tuple, cfg: dict) -> dict:
    h = ref["header"]
    prompt_ids = h["prompt_ids"]
    gen = [r["id"] for r in ref["records"] if r["phase"] == "gen"]
    got = cap.run(h["prompt"], force=gen)
    assert [r["id"] for r in got["records"]] == [r["id"] for r in ref["records"]]

    ids = prompt_ids + gen
    lp_ref, lp_got = _logp_all(torch_cap, ids), _logp_all(cap, ids)
    at = slice(len(prompt_ids) - 1, len(ids) - 1)  # the positions that chose the generated tokens
    a, b = lp_ref[at], lp_got[at]
    top1 = float((a.argmax(-1) == b.argmax(-1)).float().mean())
    kl = float((a.exp() * (a - b)).sum(-1).mean())

    gmask = np.array([r["phase"] == "gen" for r in ref["records"]])
    cr, cg = _controls(ref, cals[0], cfg), _controls(got, cals[1], cfg)
    ctl = {k: float(np.abs(cr[k] - cg[k])[gmask].mean()) for k in CONTROLS}

    pr, pg = dict(_ambient(ref, cals[0])), dict(_ambient(got, cals[1]))
    gi = [j for j, r in enumerate(ref["records"]) if r["phase"] == "gen"]
    note = np.mean([pr.get(j, {}).get("melody") == pg.get(j, {}).get("melody") for j in gi])
    chord = np.mean([pr.get(j, {}).get("chord") == pg.get(j, {}).get("chord") for j in gi])
    qr = {(j, p["recall"][2]) for j, p in pr.items() if p.get("recall")}
    qg = {(j, p["recall"][2]) for j, p in pg.items() if p.get("recall")}

    free = cap.run(h["prompt"])
    fg = [r["id"] for r in free["records"] if r["phase"] == "gen"]
    div = next((i for i, (x, y) in enumerate(zip(gen, fg)) if x != y), None)
    if div is None and len(fg) != len(gen):
        div = min(len(fg), len(gen))
    return {"n_gen": len(gen), "top1": top1, "kl": kl, "controls": ctl, "note": float(note), "chord": float(chord),
            "quotes_ref": len(qr), "quotes_got": len(qg), "quotes_same": len(qr & qg), "first_diff": div,
            "free_text": free["end"]["text"]}


def run(label: str, cfg: dict, file: Path | None = None, names: list[str] | None = None, log=print) -> dict:
    from .onnx_model import OnnxCapturer

    names = names or list(CONTRAST)
    torch_cap = Capturer(cfg)
    qcfg = {**cfg, "model": {**cfg["model"], "onnx": label}}
    cap = OnnxCapturer(qcfg, path=file)
    cal_ref = Calibration.load(cfg["model"]["id"])
    own = config.calibration_variant(cap.variant, cfg) is not None
    cal_got = Calibration.load(cfg["model"]["id"], variant=cap.variant) if own else cal_ref
    rows = {}
    for name in names:
        ref = load_trace(config.PROJECT_DIR / "examples" / f"{name}.jsonl")
        rows[name] = compare_example(name, ref, cap, torch_cap, (cal_ref, cal_got), cfg)
        r = rows[name]
        log(f"  {name:10} top1 {r['top1']:.2f}  KL {r['kl']:.3f}  ctl {np.mean(list(r['controls'].values())):.3f}  "
            f"note {r['note']:.2f}  chord {r['chord']:.2f}  quotes {r['quotes_same']}/{r['quotes_ref']}  "
            f"free diff at {r['first_diff']}")
    return {"label": label, "file": str(file or ""), "own_calibration": own, "rows": rows}


def table(res: dict) -> str:
    rows = res["rows"]
    cal = "its own calibration" if res["own_calibration"] else "PyTorch's calibration"
    out = [f"# {res['label']} vs PyTorch fp32 (teacher-forced on the examples' tokens; controls against {cal})", "",
           "| example | tokens | top-1 | KL | " + " | ".join(CONTROLS) + " | note | chord | quotes | free diff |",
           "|---|" + "---:|" * (len(CONTROLS) + 8)]
    for name, r in rows.items():
        c = " | ".join(f"{r['controls'][k]:.3f}" for k in CONTROLS)
        fd = "-" if r["first_diff"] is None else str(r["first_diff"])
        out.append(f"| {name} | {r['n_gen']} | {r['top1']:.2f} | {r['kl']:.3f} | {c} | {r['note']:.2f} | "
                   f"{r['chord']:.2f} | {r['quotes_same']}/{r['quotes_ref']} ({r['quotes_got']}) | {fd} |")
    mean = {k: np.mean([r["controls"][k] for r in rows.values()]) for k in CONTROLS}
    out.append(f"| **mean** | | {np.mean([r['top1'] for r in rows.values()]):.2f} | "
               f"{np.mean([r['kl'] for r in rows.values()]):.3f} | "
               + " | ".join(f"{mean[k]:.3f}" for k in CONTROLS)
               + f" | {np.mean([r['note'] for r in rows.values()]):.2f} | "
               f"{np.mean([r['chord'] for r in rows.values()]):.2f} | | |")
    out += ["", "Controls: mean |difference| over the generated tokens, in [0, 1]. Quotes: same / PyTorch's "
            "(the graph's). Free diff: first generated token that differs when it runs greedy on its own "
            "(- = same text).", "", "Free-running text:", ""]
    out += [f"- {name}: {r['free_text'][:100]!r}" for name, r in rows.items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sonify.onnx_compare", description=__doc__.split("\n")[0])
    p.add_argument("quant", nargs="*", default=[], help="q4 / q8 / fp32 (the exported files)")
    p.add_argument("--file", default=None, help="another .onnx to screen (label: its stem)")
    p.add_argument("--names", nargs="*", default=None)
    args = p.parse_args(argv)
    cfg = config.load()
    jobs = [(q, None) for q in args.quant] + ([(Path(args.file).stem.split(".")[-1], Path(args.file))]
                                                 if args.file else [])
    for label, file in jobs:
        print(f"{label}:")
        res = run(label, cfg, file, args.names)
        md = table(res)
        if file is None:
            out = config.PROJECT_DIR / "examples" / f"onnx-{label}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "compare.md").write_text(md)
            (out / "compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
