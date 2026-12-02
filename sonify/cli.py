"""sonify: listen to a local LLM think.

    sonify "prompt" --out out.wav          capture, then render offline
    sonify "prompt" --live                 generate and play at once
    sonify live                            type prompts, hear them (model stays loaded)
    sonify capture "prompt" [--table]      capture only, write a trace
    sonify calibrate                       run the calibration prompts
    sonify features trace.jsonl            print a trace's normalized controls
    sonify render trace.jsonl [--plot]     render a saved trace (--timing played: as heard live)
    sonify examples [names] [--sample]     render the contrast prompts into examples/
    sonify export-onnx                     the browser version's model graph (onnx/)
    sonify web                             serve the browser version locally (web/)
    sonify site --out DIR                  the browser version's site, ready to deploy

    --style ambient (any command that makes sound): the musical engine and
    ambient.toml instead of the readout sound.
    --onnx q4 (any command that captures): run the exported graph, as the
    browser will, with its own calibration.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

from . import config
from .bands import layer_bands


def _slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return s[:n] or "prompt"


def _style(p: argparse.ArgumentParser) -> None:
    p.add_argument("--style", choices=list(config.STYLES), default=None,
                   help="readout (default): hear each signal; ambient: the same signals, musical (ambient.toml)")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mapping", default=None, help="TOML file overriding mapping.toml")
    _style(p)
    p.add_argument("--model", default=None, help="HF model id (overrides [model].id)")
    p.add_argument("--device", default=None, help="cpu or mps")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--sample", action="store_true", help="sample instead of greedy")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    p.add_argument("--onnx", choices=["fp32", "q4", "q8"], default=None,
                   help="run the browser version's ONNX graph (sonify export-onnx) instead of PyTorch")


def _live_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pace", choices=["clock", "real"], default=None,
                   help="live: play at tokens/s (clock) or as generated (real)")
    p.add_argument("--audio-device", default=None, help="live: output device name substring or index")
    p.add_argument("--osc", default=None, help="live: send OSC to HOST:PORT")
    p.add_argument("--no-osc", action="store_true", help="live: no OSC")
    p.add_argument("--no-color", action="store_true", help="live: plain token text")


def _apply_live_flags(cfg: dict, args) -> None:
    lc = cfg["live"]
    if args.pace:
        lc["pace"] = args.pace
    if args.audio_device is not None:
        lc["audio_device"] = args.audio_device
    if args.osc:
        host, _, port = args.osc.rpartition(":")
        lc["osc"]["host"], lc["osc"]["port"], lc["osc"]["enabled"] = host or "127.0.0.1", int(port), True
    if args.no_osc:
        lc["osc"]["enabled"] = False
    if args.no_color:
        lc["color"] = False


def _cfg(args) -> dict:
    cfg = config.load(args.mapping, args.style)
    if args.model:
        cfg["model"]["id"] = args.model
    if args.device:
        cfg["model"]["device"] = args.device
    if args.max_new_tokens is not None:
        cfg["capture"]["max_new_tokens"] = args.max_new_tokens
    if args.sample:
        cfg["capture"]["decoding"] = "sample"
    if args.seed is not None:
        cfg["capture"]["seed"] = args.seed
    if args.chat:
        cfg["model"]["prompt_format"] = "chat"
    if args.onnx:
        cfg["model"]["onnx"] = args.onnx
    return cfg


# ---------------------------------------------------------------- reporting
def print_table(trace: dict, cfg: dict, file=sys.stdout) -> None:
    """Per-token summary. Band activity here is each layer's update norm over
    its median in *this* trace (before calibration exists), averaged per band."""
    h, recs = trace["header"], trace["records"]
    bands = layer_bands(cfg, h["n_layers"])
    D = np.array([r["layer_delta"] for r in recs])  # [T, L]
    rel = D / np.median(D, axis=0, keepdims=True)
    band_act = np.stack([rel[:, a:b].mean(1) for a, b in bands], 1)
    bl = " ".join(f"b{i}" for i in range(len(bands)))
    print(f"{'i':>3} {'ph':2} {'token':14} {'H':>5} {'surp':>5} {'p':>5}  {'top-3':38} {bl:>{5 * len(bands)}}"
          f" {'reach':>6} {'drift':>6}", file=file)
    for r, ba in zip(recs, band_act):
        tok = repr(r["text"])[1:-1][:14]
        top = " ".join(f"{repr(t)[1:-1][:7]}:{p:.2f}" for t, p in zip(r["topk"]["text"][:3], r["topk"]["p"][:3]))
        reach = np.mean(r["attn_reach"]) if "attn_reach" in r else float("nan")
        print(f"{r['i']:>3} {r['phase'][0]:2} {tok:14} {r['entropy']:5.2f} {r['surprisal']:5.2f} {r['p']:5.2f}  "
              f"{top[:38]:38} {' '.join(f'{x:4.2f}' for x in ba)} {reach:6.1f} {r['drift']:6.3f}", file=file)


def sanity_report(trace: dict, file=sys.stdout) -> list[str]:
    """Check shapes and ranges; print value ranges. Returns a list of problems."""
    h, recs = trace["header"], trace["records"]
    L, V, k = h["n_layers"], h["vocab_size"], h["capture"]["top_k"]
    bad: list[str] = []
    per_layer = ["layer_delta", "layer_delta_full", "layer_rel", "attn_reach", "attn_reach_max", "attn_far", "attn_entropy", "attn_sink"]
    for r in recs:
        for key in per_layer:
            if key in r and len(r[key]) != L:
                bad.append(f"rec {r['i']}: {key} has {len(r[key])} values, expected {L}")
        if len(r["topk"]["p"]) != k:
            bad.append(f"rec {r['i']}: top-k has {len(r['topk']['p'])}")
        if not (0 <= r["entropy"] <= math.log(V) + 1e-3):
            bad.append(f"rec {r['i']}: entropy {r['entropy']} outside [0, ln V]")
        if r["surprisal"] < -1e-4:
            bad.append(f"rec {r['i']}: negative surprisal")
        ps = r["topk"]["p"]
        if any(a < b - 1e-6 for a, b in zip(ps, ps[1:])) or sum(ps) > 1 + 1e-3:
            bad.append(f"rec {r['i']}: top-k probs not descending or sum > 1")
        if r["phase"] == "gen" and h["capture"]["decoding"] == "greedy" and r["rank"] != 0:
            bad.append(f"rec {r['i']}: greedy token has rank {r['rank']}")
        if "attn_reach" in r:
            if max(r["attn_reach_max"]) > r["pos"] + 1e-3 or min(r["attn_reach"]) < 0:
                bad.append(f"rec {r['i']}: attention reach outside [0, pos={r['pos']}]")
            for key in ("attn_far", "attn_entropy", "attn_sink"):
                if not all(-1e-4 <= x <= 1 + 1e-4 for x in r[key]):
                    bad.append(f"rec {r['i']}: {key} outside [0, 1]")
        if not (-1e-4 <= r["drift"] <= 2):
            bad.append(f"rec {r['i']}: drift {r['drift']} outside [0, 2]")

    def rng(name, a):
        a = np.asarray(a, float)
        print(f"  {name:22} min {a.min():9.4g}  median {np.median(a):9.4g}  max {a.max():9.4g}", file=file)

    print(f"\n{len(recs)} records ({sum(r['phase'] == 'gen' for r in recs)} generated), "
          f"{L} layers, {h['n_heads']} heads, vocab {V}, ln V = {math.log(V):.2f} nats", file=file)
    for key in ("entropy", "surprisal", "p", "drift", "drift_pre", "drift_ctx"):
        rng(key, [r[key] for r in recs])
    for key in per_layer:
        if key in recs[0]:
            a = np.array([r[key] for r in recs])
            rng(key + " (all layers)", a)
    D = np.array([r["layer_delta"] for r in recs])
    med = np.median(D, 0)
    print("  layer_delta median per layer: " + " ".join(f"{x:.0f}" for x in med), file=file)
    if "attn_sink" in recs[0]:
        S = np.median(np.array([r["attn_sink"] for r in recs]), 0)
        print("  attn_sink median per layer:  " + " ".join(f"{x:.2f}" for x in S), file=file)
    print("sanity: " + ("OK" if not bad else f"{len(bad)} problems"), file=file)
    for b in bad[:20]:
        print("  " + b, file=file)
    return bad


# --------------------------------------------------------------- commands
def cmd_capture(argv: list[str]) -> int:
    from .capture import make_capturer, save_trace

    p = argparse.ArgumentParser(prog="sonify capture", description="Capture a per-token trace")
    p.add_argument("prompt")
    p.add_argument("--trace", default=None, help="output JSONL (default traces/<prompt>.jsonl)")
    p.add_argument("--table", action="store_true", help="print the per-token table and sanity checks")
    _common(p)
    args = p.parse_args(argv)
    cfg = _cfg(args)
    cap = make_capturer(cfg)
    trace = cap.run(args.prompt)
    path = save_trace(trace, args.trace or config.PROJECT_DIR / "traces" / f"{_slug(args.prompt)}.jsonl")
    e = trace["end"]
    print(f"{e['n_gen']} tokens in {e['total_s']:.2f} s (prefill {trace['header']['prefill_s']:.3f} s), "
          f"stop: {e['stop_reason']}; trace -> {path}")
    print(f"text: {trace['header']['prompt']}│{e['text']}")
    if args.table:
        print()
        print_table(trace, cfg)
        sanity_report(trace)
    return 0


def cmd_calibrate(argv: list[str]) -> int:
    from . import calibrate

    p = argparse.ArgumentParser(prog="sonify calibrate", description="Run the calibration prompts")
    _common(p)
    args = p.parse_args(argv)
    cfg = _cfg(args)
    if args.max_new_tokens is not None:
        cfg["calibration"]["max_new_tokens"] = args.max_new_tokens
    base = calibrate.run(cfg)
    print(f"calibration -> {base}.npz / .json / .png")
    return 0


def print_controls(trace: dict, norm: dict, file=sys.stdout) -> None:
    """Per-token control values in [0, 1] (before smoothing)."""
    names = ["entropy", "accent", "drift", "reach", "reach_abs", "far"] + sorted(k for k in norm if k.startswith("band"))
    names = [n for n in names if n in norm]
    print(f"{'i':>3} {'ph':2} {'token':14} " + " ".join(f"{n[:7]:>7}" for n in names), file=file)
    for j, r in enumerate(trace["records"]):
        tok = repr(r["text"])[1:-1][:14]
        print(f"{r['i']:>3} {r['phase'][0]:2} {tok:14} " + " ".join(f"{norm[n][j]:7.2f}" for n in names), file=file)


def cmd_features(argv: list[str]) -> int:
    from .capture import load_trace
    from .features import Calibration, Normalizer

    p = argparse.ArgumentParser(prog="sonify features", description="Print a trace's normalized controls")
    p.add_argument("trace")
    p.add_argument("--mapping", default=None)
    args = p.parse_args(argv)
    cfg = config.load(args.mapping)
    tr = load_trace(args.trace)
    cal = Calibration.load(tr["header"]["model"], variant=config.calibration_variant(tr["header"].get("variant"), cfg))
    norm = Normalizer(cal, cfg, tr["header"]["n_layers"])(tr["records"], tr["header"])
    print_controls(tr, norm)
    return 0


def _render_and_save(trace: dict, cfg: dict, out: Path, plot: bool, timing: str = "clock") -> None:
    from .examples import measure
    from .synth import render_trace, write_wav

    audio, info = render_trace(trace, cfg, mode=timing)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_wav(out, audio, info["sr"])
    m = measure(trace, audio, info)
    print(f"{out}: {m['duration_s']:.1f} s, peak {m['peak_dbfs']:.2f} dBFS (true peak {m['true_peak_dbfs']:.2f}), "
          f"RMS {m['rms_dbfs']:.1f} dBFS, limiter {m['limiter_min_gain_db']:.1f} dB")
    if plot:
        from .plot import plot_render
        png = out.with_suffix(".png")
        plot_render(trace, audio, info, png)
        print(f"plot -> {png}")


def cmd_render(argv: list[str]) -> int:
    from .capture import load_trace

    p = argparse.ArgumentParser(prog="sonify render", description="Render a saved trace to WAV")
    p.add_argument("trace")
    p.add_argument("--out", default=None, help="WAV path (default: next to the trace)")
    p.add_argument("--plot", action="store_true", help="also write a PNG next to the WAV")
    p.add_argument("--mapping", default=None)
    p.add_argument("--tokens-per-sec", type=float, default=None)
    p.add_argument("--timing", choices=["clock", "real", "played"], default="clock",
                   help="clock: [playback] rate; real: generation timestamps; played: as live mode played it")
    _style(p)
    args = p.parse_args(argv)
    tr = load_trace(args.trace)
    style = args.style
    if style is None:  # a live trace says which style played it
        style = ((tr.get("end") or {}).get("play") or {}).get("style")
        if style not in (None, "readout"):
            print(f"style {style} (as played live; --style readout for the readout)")
    cfg = config.load(args.mapping, style)
    if args.tokens_per_sec:
        cfg["playback"]["tokens_per_sec"], cfg["playback"]["bpm"] = args.tokens_per_sec, 0
    out = Path(args.out) if args.out else Path(args.trace).with_suffix(".wav")
    _render_and_save(tr, cfg, out, args.plot, args.timing)
    return 0


def cmd_examples(argv: list[str]) -> int:
    from . import examples

    p = argparse.ArgumentParser(prog="sonify examples", description="Render the contrast prompts")
    p.add_argument("names", nargs="*", help=f"subset of {list(examples.CONTRAST)}")
    p.add_argument("--out-dir", default=None, help="default examples/ (examples/sampled/ with --sample; "
                   "another style: an <style>/ subdirectory)")
    _common(p)
    args = p.parse_args(argv)
    cfg = _cfg(args)
    base = config.PROJECT_DIR / "examples" / ("sampled" if args.sample else "") / (config.variant(cfg) or "")
    restyled = args.style not in (None, "readout")
    out = Path(args.out_dir) if args.out_dir else (base / args.style if restyled else base)
    # Another style re-renders the readout's saved traces (capturing only what's missing).
    examples.run(cfg, out, args.names or None, traces=base if restyled else None)
    print(f"\n{(out / 'summary.md').read_text()}")
    return 0


def cmd_default(argv: list[str]) -> int:
    """sonify "prompt" --out out.wav [--live]"""
    from .capture import make_capturer, save_trace

    p = argparse.ArgumentParser(prog="sonify", description="Capture a prompt and render (or play) it")
    p.add_argument("prompt")
    p.add_argument("--out", default=None, help="WAV path (default out/<prompt>.wav)")
    p.add_argument("--plot", action="store_true", help="also write a PNG next to the WAV")
    p.add_argument("--live", action="store_true", help="play while generating (--out records what played)")
    p.add_argument("--tokens-per-sec", type=float, default=None)
    _common(p)
    _live_flags(p)
    args = p.parse_args(argv)
    cfg = _cfg(args)
    if args.tokens_per_sec:
        cfg["playback"]["tokens_per_sec"], cfg["playback"]["bpm"] = args.tokens_per_sec, 0
    if args.live:
        from . import live
        _apply_live_flags(cfg, args)
        return live.main(cfg, args)
    out = Path(args.out) if args.out else config.PROJECT_DIR / "out" / f"{_slug(args.prompt)}.wav"
    trace = make_capturer(cfg).run(args.prompt)
    save_trace(trace, out.with_suffix(".jsonl"))
    print(f"{trace['end']['n_gen']} tokens: {trace['header']['prompt']}\u2502{trace['end']['text']}")
    _render_and_save(trace, cfg, out, args.plot)
    return 0


def cmd_live(argv: list[str]) -> int:
    from . import live

    p = argparse.ArgumentParser(prog="sonify live", description="Generate and play live. With a prompt: play it "
                                "and exit. Without: type prompts one after another; the model stays loaded.")
    p.add_argument("prompt", nargs="?", default=None)
    p.add_argument("--out", default=None, help="record what plays to this WAV (the whole session without a prompt)")
    p.add_argument("--plot", action="store_true", help="with a prompt: plot it (re-rendered as played)")
    p.add_argument("--tokens-per-sec", type=float, default=None)
    _common(p)
    _live_flags(p)
    args = p.parse_args(argv)
    cfg = _cfg(args)
    if args.tokens_per_sec:
        cfg["playback"]["tokens_per_sec"], cfg["playback"]["bpm"] = args.tokens_per_sec, 0
    _apply_live_flags(cfg, args)
    return live.main(cfg, args) if args.prompt else live.repl(cfg, args)


def cmd_export_onnx(argv: list[str]) -> int:
    from . import onnx_model

    p = argparse.ArgumentParser(prog="sonify export-onnx", description="Export the model step + trace features "
                                "to ONNX for the browser version (onnx/), then quantize")
    p.add_argument("--quant", nargs="*", default=["q4", "q8"], choices=["q4", "q8"])
    p.add_argument("--mapping", default=None)
    p.add_argument("--model", default=None)
    args = p.parse_args(argv)
    cfg = config.load(args.mapping)
    if args.model:
        cfg["model"]["id"] = args.model
    meta = onnx_model.export(cfg, args.quant)
    for q in meta["quant"]:
        err, peak = onnx_model.check_export(cfg, q)
        meta["quant"][q].update(check_max_rel_err=err, check_peak_differ=peak)
        print(f"{q}: onnxruntime vs PyTorch capture, max relative error {err:.2e}, attn_peak differs {peak:.1%}")
    _, meta_path = onnx_model.paths(cfg["model"]["id"], "fp32")
    import json
    meta_path.write_text(json.dumps(meta, indent=1))
    return 0


def cmd_web(argv: list[str]) -> int:
    from . import web

    p = argparse.ArgumentParser(prog="sonify web", description="Build web/model/ and serve web/ locally "
                                "(the browser version; open /bench.html)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--quant", default="q8", choices=["q8", "q4", "fp32"])
    p.add_argument("--mapping", default=None)
    args = p.parse_args(argv)
    return web.main(config.load(args.mapping), args.port, args.quant)


def cmd_site(argv: list[str]) -> int:
    from . import web

    p = argparse.ArgumentParser(prog="sonify site", description="Write the browser version's site, ready to "
                                "deploy: the page, its scripts, model/ and _headers")
    p.add_argument("--out", required=True, help="directory to write into (other files there are kept)")
    p.add_argument("--model-url", default=None,
                   help="where the ONNX graph is served (default: copy it into the site's model/)")
    p.add_argument("--quant", default="q8", choices=["q8", "q4", "fp32"])
    p.add_argument("--mapping", default=None)
    args = p.parse_args(argv)
    man = web.build_site(config.load(args.mapping), args.out, args.model_url, args.quant)
    print(f"site -> {args.out}  (graph: {man['model_url']}, {man['model_bytes'] / 1e6:.0f} MB, "
          f"sha256 {man['model_sha256'][:16]}...)")
    return 0


COMMANDS = {"capture": cmd_capture, "calibrate": cmd_calibrate, "features": cmd_features,
            "render": cmd_render, "examples": cmd_examples, "live": cmd_live, "export-onnx": cmd_export_onnx,
            "web": cmd_web, "site": cmd_site}


def main(argv: list[str] | None = None) -> int:
    import os
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in COMMANDS:
        return COMMANDS[argv[0]](argv[1:])
    if argv and not argv[0].startswith("-"):
        return cmd_default(argv)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
