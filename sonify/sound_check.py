"""Browser phase 3 check: the JS sound engines (web/js/sound/) against
synth.render_trace, sample for sample, on the six example traces in both
styles. The readout's noise comes from numpy's generator in Python; the JS
side is fed the same stream (web/test/render.mjs --noise), so everything
is compared. Accent clicks use numpy's noise in both (web/model/sound.json).

Per example and style: the worst |difference| of the float output, how many
16-bit samples differ, the worst control difference, and whether the
engines played the same notes (the "played" events).

Then (unless --no-worklet) the same renders through the AudioWorklet
(web/js/sound/processor.js) in headless Chrome's OfflineAudioContext,
against the JS render: the browser's audio path, float32 output.

    python -m sonify.sound_check [--names ...] [--styles readout ambient]   -> examples/web-q8/sound.md
Needs node (22+) and, for the worklet, Google Chrome (playwright).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import config
from .capture import load_trace
from .examples import CONTRAST

NODE_SCRIPT = config.PROJECT_DIR / "web" / "test" / "render.mjs"
DATA_DIR = config.PROJECT_DIR / "web" / "test" / "data"  # renders for the worklet check (not in git)

WORKLET_JS = """async ([name, style]) => {
  const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return r; };
  const bundle = await (await get('model/sound.json')).json();
  const trace = await (await get(`test/data/${name}.json`)).json();
  const ref = new Float64Array(await (await get(`test/data/${style}-${name}.f64`)).arrayBuffer());
  const noise = style === 'readout'
    ? new Float64Array(await (await get(`test/data/noise-${name}.f64`)).arrayBuffer()) : null;
  const { traceSchedule } = await import('./js/sound/client.js');
  const cfg = bundle.styles[style];
  const s = traceSchedule(trace, cfg, bundle);
  const len = ref.length / 2;
  const ctx = new OfflineAudioContext({ numberOfChannels: 2, length: len, sampleRate: cfg.synth.sample_rate });
  await ctx.audioWorklet.addModule('js/sound/processor.js');
  const node = new AudioWorkletNode(ctx, 'sonify', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2],
    processorOptions: { bundle, style, controls: s.controls, schedule: s.events, noise } });
  let played = 0;
  node.port.onmessage = (e) => { if (e.data.type === 'played') played++; };
  node.connect(ctx.destination);
  const t0 = performance.now();
  const buf = await ctx.startRendering();
  const ms = performance.now() - t0;
  const fade = Math.trunc(0.05 * cfg.synth.sample_rate);  // render_trace fades the last 50 ms; the worklet doesn't
  let maxAbs = 0, maxF32 = 0, lsb = 0, f32Differ = 0;
  const q = (x) => Math.min(32767, Math.max(-32768, Math.round(x * 32767)));
  for (let ch = 0; ch < 2; ch++) {
    const y = buf.getChannelData(ch);
    for (let i = 0; i < len - fade; i++) {
      const r = ref[ch * len + i];
      maxAbs = Math.max(maxAbs, Math.abs(y[i] - r));
      maxF32 = Math.max(maxF32, Math.abs(y[i] - Math.fround(r)));
      if (y[i] !== Math.fround(r)) f32Differ++;
      if (q(y[i]) !== q(r)) lsb++;
    }
  }
  await new Promise((r) => setTimeout(r, 50));
  return { maxAbs, maxF32, f32Differ, lsb, samples: 2 * (len - fade), ms, seconds: len / cfg.synth.sample_rate, played,
           ua: navigator.userAgent };
}"""


def _close(a, b, tol=1e-9) -> bool:
    """Same structure, numbers within tol (what an engine says it played)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float, np.floating, np.integer)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    return a == b


def check_one(name: str, style: str, bundle_path: Path, tmp: Path) -> dict:
    from .synth import render_trace

    cfg = config.load(style=style)
    trace = load_trace(config.PROJECT_DIR / "examples" / f"{name}.jsonl")
    py, info = render_trace(trace, cfg, meter=False)
    N = int(cfg["synth"]["block"])
    n_blocks = len(py) // N
    tpath = tmp / f"{name}.json"
    tpath.write_text(json.dumps(trace))
    out = tmp / f"{style}-{name}.f64"
    cmd = ["node", str(NODE_SCRIPT), "--bundle", str(bundle_path), "--trace", str(tpath), "--style", style,
           "--out", str(out), "--info", str(tmp / "info.json")]
    if cfg["synth"].get("engine", "readout") == "readout":
        noise = np.random.default_rng(int(cfg["synth"]["seed"])).standard_normal(2 * N * n_blocks)
        noise.astype(np.float64).tofile(tmp / f"noise-{name}.f64")
        cmd += ["--noise", str(tmp / f"noise-{name}.f64")]
    subprocess.run(cmd, check=True)
    js_flat = np.fromfile(out, dtype=np.float64)
    js = np.stack([js_flat[: len(js_flat) // 2], js_flat[len(js_flat) // 2:]], 1)
    jinfo = json.loads((tmp / "info.json").read_text())

    assert js.shape == py.shape, (js.shape, py.shape)
    diff = np.abs(js - py)
    q = lambda x: np.clip(np.round(x * 32767.0), -32768, 32767)
    lsb = int((q(js) != q(py)).sum())
    norm = info["norm"]
    ctl = max(float(np.nanmax(np.abs(np.array([c[k] for c in jinfo["controls"]]) - norm[k]))) for k in norm)
    pp = info["played"]
    jp = [(j, p) for j, p in jinfo["played"]]
    same_played = len(pp) == len(jp) and all(a[0] == b[0] and _close(_jsonable(a[1]), b[1]) for a, b in zip(pp, jp))
    bad = next((k for k, (a, b) in enumerate(zip(pp, jp)) if not (a[0] == b[0] and _close(_jsonable(a[1]), b[1]))), None)
    return {
        "seconds": len(py) / int(cfg["synth"]["sample_rate"]), "max_abs": float(diff.max()),
        "max_abs_dbfs": 20 * math.log10(max(float(diff.max()), 1e-300)),
        "lsb_differ": lsb, "samples": int(py.size), "ctl_max_abs": ctl,
        "played_same": bool(same_played), "played_n": len(pp), "first_played_diff": bad,
        "js_ms": jinfo["ms"], "realtime_x": len(py) / int(cfg["synth"]["sample_rate"]) / (jinfo["ms"] / 1000),
        "limiter_js": jinfo["limiter"], "limiter_py": {"minGain": info["limiter_min_gain"], "clipped": info["limiter_clipped"]},
    }


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def worklet_check(jobs: list[tuple[str, str]], log=print) -> dict:
    """The JS renders again, through the AudioWorklet in headless Chrome."""
    import asyncio
    import threading

    from playwright.async_api import async_playwright

    from . import web

    srv = web.make_server(0, quiet=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://localhost:{srv.server_address[1]}/bench.html"

    async def run():
        out = {}
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel="chrome", headless=True)
            page = await browser.new_page()
            page.set_default_timeout(20 * 60 * 1000)
            await page.goto(url)
            for style, name in jobs:
                r = await page.evaluate(WORKLET_JS, [name, style])
                out[(style, name)] = r
                log(f"  worklet {style:8} {name:10} max|diff| {r['maxAbs']:.1e} (vs float32 {r['maxF32']:.1e}, "
                    f"{r['f32Differ']} differ)  "
                    f"16-bit {r['lsb']}  {r['seconds'] / (r['ms'] / 1000):.1f}x realtime", flush=True)
            await browser.close()
        return out

    try:
        return asyncio.run(run())
    finally:
        srv.shutdown()


def table(rows: dict, wrows: dict | None = None) -> str:
    out = ["# JS sound engines vs Python (synth.render_trace)", "",
           "Six example traces, both styles; the JS readout is fed numpy's noise stream. max |diff| is over the "
           "float output; 16-bit = samples whose 16-bit value differs; controls = worst |difference| of the "
           "normalized controls; played = the engine's note events identical (to 1e-9).", "",
           "| style | example | seconds | max \\|diff\\| | 16-bit | controls | played | JS speed |",
           "|---|---|---:|---:|---:|---:|---|---:|"]
    for (style, name), r in rows.items():
        out.append(f"| {style} | {name} | {r['seconds']:.1f} | {r['max_abs']:.1e} ({r['max_abs_dbfs']:.0f} dBFS) | "
                   f"{r['lsb_differ']} of {r['samples']} | {r['ctl_max_abs']:.1e} | "
                   f"{'same' if r['played_same'] else 'DIFFER at ' + str(r['first_played_diff'])} ({r['played_n']}) | "
                   f"{r['realtime_x']:.1f}x realtime |")
    if wrows:
        out += ["", "## Through the AudioWorklet (headless Chrome, OfflineAudioContext)", "",
                "The same schedules rendered by web/js/sound/processor.js in Chrome's audio engine, against the JS "
                "render above (all but render_trace's final 50 ms fade). The output is float32: max |diff| is that "
                "rounding (\"vs float32\": against the JS render rounded to float32).", "",
                "| style | example | max \\|diff\\| | vs float32 | not the float32 rounding | 16-bit | played | speed |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (style, name), r in wrows.items():
            out.append(f"| {style} | {name} | {r['maxAbs']:.1e} | {r['maxF32']:.1e} | {r.get('f32Differ', '?')} | "
                       f"{r['lsb']} of {r['samples']} | "
                       f"{r['played']} | {r['seconds'] / (r['ms'] / 1000):.1f}x realtime |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sonify.sound_check", description=__doc__.split("\n")[0])
    p.add_argument("--names", nargs="*", default=list(CONTRAST))
    p.add_argument("--styles", nargs="*", default=["readout", "ambient"])
    p.add_argument("--no-worklet", action="store_true", help="skip the AudioWorklet check in Chrome")
    args = p.parse_args(argv)
    from . import web

    bundle_path = web.MODEL_DIR / "sound.json"
    if not bundle_path.exists():
        web.build_model_dir(config.load())
    rows = {}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for style in args.styles:
            for name in args.names:
                r = check_one(name, style, bundle_path, DATA_DIR if not args.no_worklet else Path(td))
                rows[(style, name)] = r
                print(f"  {style:8} {name:10} max|diff| {r['max_abs']:.1e}  16-bit {r['lsb_differ']:5d}  "
                      f"ctl {r['ctl_max_abs']:.1e}  played {'same' if r['played_same'] else 'DIFFER'}  "
                      f"{r['realtime_x']:.1f}x realtime", flush=True)
    wrows = None if args.no_worklet else worklet_check(list(rows))
    if not args.no_worklet:
        import shutil
        shutil.rmtree(DATA_DIR, ignore_errors=True)  # ~400 MB of renders
    md = table(rows, wrows)
    dest = config.PROJECT_DIR / "examples" / "web-q8"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "sound.md").write_text(md)
    (dest / "sound.json").write_text(json.dumps({"js": {f"{s}/{n}": r for (s, n), r in rows.items()},
                                                 "worklet": {f"{s}/{n}": r for (s, n), r in (wrows or {}).items()}},
                                                indent=1))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
