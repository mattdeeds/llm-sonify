"""Browser phase 2 check: run the contrast prompts in headless Chrome
(web/bench.html, WebGPU and WASM) and compare each browser trace with
Python's onnxruntime running the same graph (OnnxCapturer).

Per prompt and backend:
  text       greedy, 64 tokens: the first generated token that differs from Python's
  features   teacher-forced on Python's tokens: mean |difference| of the
             normalized controls (PyTorch's calibration), the worst raw
             entropy difference, attn_peak and top-k agreement
  ambient    what the ambient engine plays from each trace: same melody note, same chord, quotes
  speed      prefill, median step, tokens/s
On the first backend, also: the tokenizer against transformers' on varied
text, step time over a long generation, and stopping a run.

    python -m sonify.web_check [--eps webgpu wasm] [--names ...]   -> examples/web-q8/check.md
Needs `uv sync --extra web` and Google Chrome.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import threading
import time

import numpy as np

from . import config
from .capture import save_trace
from .examples import CONTRAST
from .features import Calibration
from .onnx_compare import CONTROLS, _ambient, _controls

MAX_NEW = 64
LONG_NEW = 448
TOKENIZER_TEXTS = [
    "  leading spaces\tand\ttabs\n\n\nnewlines   ",
    "Ünïcödé façade naïve café — “quotes” ‘single’ … Ａｂｃ full-width, e\u0301 combining, ﬁ ligature, \u200b zero width",
    "日本語のテキストと中文混合，还有한국어 and العربية",
    "emoji 🎵🎶👩‍👩‍👧 flags 🇫🇷 ✓",
    "def f(x):\n\treturn x**2  # comment\n\n\n    pass",
    "1234567890 3.14159 1e-9 $100,000 2026-11-25 12:00",
    "<|im_start|>user\nhi<|im_end|> <think>",
    "a" * 300 + " " + "ab" * 100,
    "",
]


def _gen(trace: dict) -> list[int]:
    return [r["id"] for r in trace["records"] if r["phase"] == "gen"]


def compare(ref: dict, got: dict, cal: Calibration, cfg: dict) -> dict:
    """Two traces of the same tokens: Python's (ref) and the browser's."""
    assert [r["id"] for r in ref["records"]] == [r["id"] for r in got["records"]]
    gmask = np.array([r["phase"] == "gen" for r in ref["records"]])
    cr, cg = _controls(ref, cal, cfg), _controls(got, cal, cfg)
    ctl = {k: float(np.abs(cr[k] - cg[k])[gmask].mean()) for k in CONTROLS}
    ent = max(abs(a["entropy"] - b["entropy"]) for a, b in zip(ref["records"], got["records"]))
    peak = np.mean([np.mean(np.array(a["attn_peak"]) == np.array(b["attn_peak"]))
                    for a, b in zip(ref["records"], got["records"])])
    topk = np.mean([a["topk"]["ids"] == b["topk"]["ids"] for a, b in zip(ref["records"], got["records"])])
    pr, pg = dict(_ambient(ref, cal)), dict(_ambient(got, cal))
    gi = [j for j, r in enumerate(ref["records"]) if r["phase"] == "gen"]
    note = np.mean([pr.get(j, {}).get("melody") == pg.get(j, {}).get("melody") for j in gi])
    chord = np.mean([pr.get(j, {}).get("chord") == pg.get(j, {}).get("chord") for j in gi])
    qr = {(j, p["recall"][2]) for j, p in pr.items() if p.get("recall")}
    qg = {(j, p["recall"][2]) for j, p in pg.items() if p.get("recall")}
    return {"controls": ctl, "ctl": float(np.mean(list(ctl.values()))), "entropy_max_abs": float(ent),
            "peak": float(peak), "topk": float(topk), "note": float(note), "chord": float(chord),
            "quotes_same": len(qr & qg), "quotes_ref": len(qr)}


def speed(trace: dict) -> dict:
    e = trace["end"]
    steps = e.get("step_ms") or []
    return {"prefill_ms": 1000 * e["prefill_s"], "n_prompt": len(trace["header"]["prompt_ids"]),
            "step_ms": statistics.median(steps) if steps else float("nan"),
            "tok_s": e["n_gen"] / max(e["total_s"] - e["prefill_s"], 1e-9)}


async def browser_runs(url: str, eps: list[str], jobs: dict, log=print) -> dict:
    """jobs: name -> (prompt, python gen ids). Returns {ep: {"ready": ..., name: {"free", "forced"}}}."""
    from playwright.async_api import async_playwright

    out: dict = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        for ep in eps:
            page = await browser.new_page()
            msgs = []
            page.on("console", lambda m: msgs.append(f"{m.type}: {m.text}"))
            page.set_default_timeout(30 * 60 * 1000)
            await page.goto(url)
            t0 = time.time()
            ready = await page.evaluate("ep => bench.load(ep)", ep)
            ready["load_s"] = time.time() - t0
            ready["console"] = [m for m in msgs if "favicon" not in m and "404" not in m]
            out[ep] = {"ready": ready}
            log(f"{ep}: ready in {ready['load_s']:.1f} s (session {ready['session_ms'] / 1000:.1f} s)")
            # One warm-up run: the first run compiles the GPU kernels.
            await page.evaluate("() => bench.run('Hello', {maxNew: 2, includePrompt: false})")
            if ep == eps[0]:
                out["extras"] = await extras(page, log)
            for name, (prompt, ref_gen) in jobs.items():
                free = await page.evaluate("([p, n]) => bench.run(p, {maxNew: n})", [prompt, MAX_NEW])
                forced = free if _gen(free) == ref_gen else await page.evaluate(
                    "([p, f]) => bench.run(p, {force: f})", [prompt, ref_gen])
                out[ep][name] = {"free": free, "forced": forced}
                s = speed(free)
                log(f"  {name:10} {s['tok_s']:5.1f} tok/s  step {s['step_ms']:5.1f} ms  prefill {s['prefill_ms']:5.0f} ms"
                    f"  {free['end']['text'][:50]!r}")
            await page.close()
        await browser.close()
    return out


async def extras(page, log=print) -> dict:
    """Tokenizer parity, a long generation, and the stop message."""
    from transformers import AutoTokenizer

    from .calibrate import PROMPTS

    cfg = config.load()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["id"])
    texts = TOKENIZER_TEXTS + PROMPTS + list(CONTRAST.values())
    js = await page.evaluate("t => bench.tokenize(t)", texts)
    bad = []
    for k, t in enumerate(texts):
        ids = tok(t).input_ids
        ok = (ids == js["ids"][k] and tok.decode(ids) == js["decoded"][k]
              and [tok.decode([i]) for i in ids] == js["pieces"][k])
        if not ok:
            bad.append({"text": t[:60], "py": ids[:12], "js": js["ids"][k][:12]})
    log(f"  tokenizer: {len(texts) - len(bad)}/{len(texts)} texts match (ids, decode, per-token decode)")
    long = await page.evaluate("n => bench.run('Once upon a time', {maxNew: n})", LONG_NEW)
    st = long["end"]["step_ms"]
    early, late = statistics.median(st[:32]), statistics.median(st[-32:])
    log(f"  long run: {long['end']['n_gen']} tokens, median step {early:.1f} ms (first 32) -> {late:.1f} ms (last 32)")
    stop = await page.evaluate("""async () => {
        const p = bench.run('Once upon a time', {maxNew: 400});
        await new Promise(r => setTimeout(r, 1500));
        const t0 = performance.now(); bench.stop(); const t = await p;
        return {stop: t.end.stop_reason, n_gen: t.end.n_gen, ms: performance.now() - t0}; }""")
    log(f"  stop: {stop}")
    return {"tokenizer_texts": len(texts), "tokenizer_bad": bad, "long_n": long["end"]["n_gen"],
            "long_step_ms_first32": early, "long_step_ms_last32": late, "stop": stop}


def table(res: dict) -> str:
    lines = ["# Browser vs Python onnxruntime (q8 graph)", "",
             "Teacher-forced on Python's tokens: controls = mean |difference| of the ten main controls in [0, 1] "
             "(PyTorch's calibration); entropy = worst |difference| in nats; peak / top-k = share of attn_peak "
             "values / top-6 lists that match; note / chord / quotes = what the ambient engine plays. "
             "Text: first generated token that differs from Python's greedy run (- = same 64 tokens).", ""]
    for ep, r in res["eps"].items():
        rd = r["ready"]
        lines += [f"## {ep}", "",
                  f"Download {rd['fetch_ms'] / 1000:.1f} s (localhost), session {rd['session_ms'] / 1000:.1f} s, "
                  f"onnxruntime-web {rd['ort']}, {rd['threads']} WASM threads, cross-origin isolated "
                  f"{rd['crossOriginIsolated']}.", "",
                  "| example | text | controls | entropy | peak | top-k | note | chord | quotes | prefill | step | tokens/s |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, x in r["rows"].items():
            c, s = x["cmp"], x["speed"]
            fd = "-" if x["first_diff"] is None else str(x["first_diff"])
            lines.append(f"| {name} | {fd} | {c['ctl']:.4f} | {c['entropy_max_abs']:.1e} | {c['peak']:.1%} | "
                         f"{c['topk']:.0%} | {c['note']:.0%} | {c['chord']:.0%} | {c['quotes_same']}/{c['quotes_ref']} | "
                         f"{s['prefill_ms']:.0f} ms ({s['n_prompt']}) | {s['step_ms']:.0f} ms | {s['tok_s']:.1f} |")
        lines.append("")
    x = res.get("extras")
    if x:
        lines += ["## Extras (first backend)", "",
                  f"- Tokenizer: {x['tokenizer_texts'] - len(x['tokenizer_bad'])} of {x['tokenizer_texts']} texts give "
                  "the same ids, decode and per-token decode as transformers (edge cases, the 22 calibration prompts, "
                  "the 6 examples)." + (f" Differ: {x['tokenizer_bad']}" if x["tokenizer_bad"] else ""),
                  f"- Long run: {x['long_n']} tokens; median step {x['long_step_ms_first32']:.1f} ms over the first 32, "
                  f"{x['long_step_ms_last32']:.1f} ms over the last 32.",
                  f"- Stop after 1.5 s of a 400-token run: stop reason `{x['stop']['stop']}` after {x['stop']['n_gen']} "
                  f"tokens, {x['stop']['ms']:.0f} ms after the request.", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sonify.web_check", description=__doc__.split("\n")[0])
    p.add_argument("--eps", nargs="*", default=["webgpu", "wasm"])
    p.add_argument("--names", nargs="*", default=list(CONTRAST))
    args = p.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from . import web
    from .onnx_model import OnnxCapturer

    cfg = config.load()
    web.build_model_dir(cfg, "q8")
    srv = web.make_server(0, quiet=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://localhost:{srv.server_address[1]}/bench.html"

    qcfg = {**cfg, "model": {**cfg["model"], "onnx": "q8"}}
    cap = OnnxCapturer(qcfg)
    cal = Calibration.load(cfg["model"]["id"])
    print("python onnxruntime (q8, CPU):")
    ref = {}
    for name in args.names:
        ref[name] = cap.run(CONTRAST[name], max_new_tokens=MAX_NEW)
        print(f"  {name:10} {ref[name]['end']['text'][:50]!r}")
    runs = asyncio.run(browser_runs(url, args.eps, {n: (CONTRAST[n], _gen(ref[n])) for n in args.names}))

    out_dir = config.PROJECT_DIR / "out" / "web"
    res = {"eps": {}, "extras": runs.get("extras")}
    for ep in args.eps:
        rows = {}
        if ep not in runs:
            continue
        for name in args.names:
            free, forced = runs[ep][name]["free"], runs[ep][name]["forced"]
            save_trace(free, out_dir / ep / f"{name}.jsonl")
            a, b = _gen(ref[name]), _gen(free)
            fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            if fd is None and len(a) != len(b):
                fd = min(len(a), len(b))
            rows[name] = {"first_diff": fd, "cmp": compare(ref[name], forced, cal, cfg), "speed": speed(free),
                          "text": free["end"]["text"]}
        res["eps"][ep] = {"ready": runs[ep]["ready"], "rows": rows}
    md = table(res)
    dest = config.PROJECT_DIR / "examples" / "web-q8"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "check.md").write_text(md)
    (dest / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(md)
    srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
