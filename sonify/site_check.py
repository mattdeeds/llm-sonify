"""Browser phase 4 check: the site (web/index.html) in headless Chrome,
driven through window.site as a visitor would use it.

  live    each style, the six contrast prompts played live (WebGPU): the
          browser's playback times (t_play) against features.token_onsets
          (clock pace), the AudioContext time each token's sound starts
          against its slot, the text shown for every token played, and what
          the engine played against Python's render of the same trace
          (`--timing played`)
  stop    Stop during a long answer: the run ends, queued tokens are dropped
  midi    MIDI out through a stand-in port: notes stamped with the time
          they are heard, sent ahead of it, and every note released
  cache   a second visit loads the model from the Cache API
  wasm    the CPU backend, with and without cross-origin isolation (a host
          that can't set the headers runs WASM on one thread)

    python -m sonify.site_check [--max-new 24]   -> examples/web-q8/site.md
Needs `uv sync --extra web` and Google Chrome.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time

import numpy as np

from . import config
from .examples import CONTRAST
from .features import Calibration, token_onsets


def _close(a, b, tol=1e-9) -> bool:
    """Same structure, numbers within tol (JSON from JS vs numpy values from Python)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    return a == b


def _plain(x):
    """numpy values and tuples -> JSON types, as the browser's dicts arrive."""
    return json.loads(json.dumps(x, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def check_run(res: dict, cfg: dict, cal: Calibration) -> dict:
    """One live run from the page: its schedule, sound start times, text and engine events."""
    from .synth import render_trace

    tr, shown = res["trace"], res["shown"]
    recs = tr["records"]
    played = [r for r in recs if "t_play" in r]
    sweep = cfg["playback"]["prompt"] == "sweep"
    sched = [r for r in recs if sweep or r["phase"] == "gen"]
    on = token_onsets(sched, cfg, "clock")
    tp = np.array([r["t_play"] for r in played])
    ref = on[:len(played)]
    sched_err = float(np.abs((tp - tp[0]) - (ref - ref[0])).max()) if len(played) else float("nan")
    block = cfg["synth"]["block"] / cfg["synth"]["sample_rate"]
    by_i = {r["i"]: r for r in recs}
    ctx = np.array([s["ctxTime"] for s in shown])
    tps = np.array([by_i[s["i"]]["t_play"] for s in shown])
    start_err = float(np.abs((ctx - ctx[0]) - (tps - tps[0])).max()) if len(shown) else float("nan")
    order_ok = [s["i"] for s in shown] == [r["i"] for r in sorted(played, key=lambda r: (r["t_play"], r["i"]))]
    # Python's render of the trace as played: the same tokens, same blocks, same notes?
    _, info = render_trace(tr, cfg, cal=cal, mode="played")
    py = [(recs[i]["i"], _plain(p)) for i, p in info["played"]]
    js = [(s["i"], s["played"]) for s in shown]
    same = sum(a[0] == b[0] and _close(a[1], b[1]) for a, b in zip(py, js))
    gen = [r for r in recs if r["phase"] == "gen"]
    e = tr["end"]
    return {
        "n_records": len(recs), "n_played": len(played), "n_shown": len(shown), "order_ok": order_ok,
        "sched_err": sched_err, "start_err": start_err, "block_s": block,
        "events_same": same, "events_py": len(py), "release": e["play"]["release"],
        "seconds": res["wall_s"], "tok_s": e["n_gen"] / max(e["total_s"] - e["prefill_s"], 1e-9),
        "text": "".join(r["text"] for r in gen), "error": res["error"],
    }


PLAY = "([p, s, n]) => site.play(p, {style: s, maxNew: n})"


async def open_page(ctx, url, log):
    page = await ctx.new_page()
    msgs: list[str] = []
    page.on("console", lambda m: msgs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: msgs.append(f"pageerror: {e}"))
    page.set_default_timeout(20 * 60 * 1000)
    await page.goto(url)
    await page.wait_for_function("() => !document.getElementById('load').disabled")
    return page, msgs


async def timed_load(page, ep="auto") -> dict:
    t0 = time.time()
    ready = await page.evaluate("ep => site.load({ep})", ep)
    ready["load_s"] = time.time() - t0
    return ready


async def timed_play(page, prompt, style, n) -> dict:
    t0 = time.time()
    res = await page.evaluate(PLAY, [prompt, style, n])
    res["wall_s"] = time.time() - t0
    return res


# A stand-in MIDI port that records what the page sends: [performance.now(), timestamp, bytes].
FAKE_MIDI = """(() => {
  const sent = [];
  const port = { id: "check", name: "Check port", send(d, ts) { sent.push([performance.now(), ts ?? null, Array.from(d)]); },
                 clear() {} };
  navigator.requestMIDIAccess = async () => ({ outputs: new Map([["check", port]]), inputs: new Map(), onstatechange: null });
  window.__midi = sent;
})();"""

MIDI_PLAY = """async ([prompt, style, n, split]) => {
  const $ = (id) => document.getElementById(id);
  if (!$("midi-connect").hidden) {
    $("midi-connect").click();
    while ($("midi-out").options.length < 2) await new Promise(r => setTimeout(r, 20));
  }
  $("midi-split").value = split ? "split" : "one";
  $("midi-split").dispatchEvent(new Event("change"));
  $("midi-out").value = "check";
  $("midi-out").dispatchEvent(new Event("change"));
  $("builtin").checked = false;
  $("builtin").dispatchEvent(new Event("change"));
  await new Promise(r => setTimeout(r, 300));
  const muted = site.state.out.gain.value;
  $("builtin").checked = true;
  $("builtin").dispatchEvent(new Event("change"));
  window.__midi.length = 0;
  const res = await site.play(prompt, {style, maxNew: n});
  await new Promise(r => setTimeout(r, 200));
  return { sent: window.__midi.slice(), muted, note: $("midi-note").textContent,
           shown: res.shown.map(s => ({ at: s.at, melody: s.played.melody ?? null, recall: s.played.recall ?? null })) };
}"""


def midi_report(res: dict) -> dict:
    """MIDI out against what was heard: each melody note-on against the time
    its token's text was shown (that frame, so a little after the sound), how
    far ahead each message was sent, and whether every note was released."""
    sent = res["sent"]
    ons = [(ts, d) for _, ts, d in sent if d[0] & 0xF0 == 0x90 and d[2] > 0]
    lag = []
    for sh in res["shown"]:
        if sh["melody"] is None:
            continue
        cand = [ts for ts, d in ons if d[0] & 0x0F == 0 and d[1] == round(sh["melody"]) and ts <= sh["at"] + 50]
        if cand:
            lag.append(sh["at"] - max(cand))
    held: dict = {}
    order = sorted(range(len(sent)), key=lambda k: (sent[k][1] if sent[k][1] is not None else sent[k][0], k))
    for k in order:
        d = sent[k][2]
        kind, key = d[0] & 0xF0, (d[0] & 0x0F, d[1])
        if kind == 0x90 and d[2] > 0:
            held[key] = held.get(key, 0) + 1
        elif kind == 0x80 or (kind == 0x90 and d[2] == 0):
            held[key] = max(0, held.get(key, 0) - 1)
    lead = [ts - t for t, ts, _ in sent if ts is not None]
    chans = sorted({d[0] & 0x0F for _, d in ons})
    return {"n_sent": len(sent), "n_on": len(ons), "n_cc": sum(d[0] & 0xF0 == 0xB0 for _, _, d in sent),
            "channels": [c + 1 for c in chans], "melody_tokens": sum(sh["melody"] is not None for sh in res["shown"]),
            "melody_found": len(lag), "lag_ms_max": max(lag, default=float("nan")),
            "lag_ms_median": sorted(lag)[len(lag) // 2] if lag else float("nan"),
            "lead_ms_min": min(lead, default=float("nan")), "late": sum(x < 0 for x in lead),
            "stuck": sum(held.values()), "recalls": sum(sh["recall"] is not None for sh in res["shown"]),
            "muted_gain": res["muted"], "note": res["note"]}


def _noise(msgs: list[str]) -> list[str]:
    """Console lines that matter (not onnxruntime's node-placement warning)."""
    return [m for m in msgs if "VerifyEachNodeIsAssignedToAnEp" not in m and "favicon" not in m]


async def run_checks(url: str, url_open: str, max_new: int, profile: str, names: list[str], log=print) -> dict:
    from playwright.async_api import async_playwright

    cfgs = {s: config.load(style=s) for s in config.STYLES}
    cal = Calibration.load(cfgs["readout"]["model"]["id"])
    out: dict = {"live": {}, "console": {}}
    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(
            profile, channel="chrome", headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        await ctx.add_init_script(FAKE_MIDI)
        # --- first visit: download, store, play everything
        page, msgs = await open_page(ctx, url, log)
        out["button_first"] = await page.text_content("#load")
        ready = await timed_load(page)
        out["ready_first"] = ready
        log(f"first visit: {ready['ep']}, from {ready['from']}, stored {ready['stored']}, {ready['load_s']:.1f} s "
            f"(session {ready['session_ms'] / 1000:.1f} s, warm-up {ready['warm_ms'] / 1000:.1f} s)")
        for style in ("ambient", "readout"):
            for name in names:
                res = await timed_play(page, CONTRAST[name], style, max_new)
                c = check_run(res, cfgs[style], cal)
                out["live"][f"{style}/{name}"] = c
                log(f"  {style:8} {name:10} played {c['n_played']:3}/{c['n_records']:3} shown {c['n_shown']:3} "
                    f"slots {c['sched_err']:.1e} s  starts {c['start_err'] * 1000:.2f} ms  "
                    f"engine {c['events_same']}/{c['events_py']}  {c['seconds']:.1f} s")
        # --- Stop during a long answer
        stop = await page.evaluate("""async (p) => {
            const run = site.play(p, {style: 'ambient', maxNew: 256});
            await new Promise(r => setTimeout(r, 6000));
            const t0 = performance.now(); site.stop(); const res = await run;
            return {...res, stop_ms: performance.now() - t0}; }""", CONTRAST["recall"])
        tr = stop["trace"]
        rel = tr["end"]["play"]["release"]
        out["stop"] = {
            "halted": stop["halted"], "stop_reason": tr["end"]["stop_reason"], "n_records": len(tr["records"]),
            "n_played": sum("t_play" in r for r in tr["records"]), "n_shown": len(stop["shown"]),
            "late": sum(r.get("t_play", -1) >= rel for r in tr["records"]), "ms": stop["stop_ms"],
            "error": stop["error"]}
        log(f"  stop: {out['stop']}")
        # --- MIDI out (a recording stand-in port), both styles, then all on one channel
        out["midi"] = {}
        for style, split in (("ambient", True), ("readout", True), ("ambient", False)):
            res = await page.evaluate(MIDI_PLAY, [CONTRAST["recall"], style, max_new, split])
            m = midi_report(res)
            out["midi"][f"{style}, {'channels 1-5' if split else 'all on channel 1'}"] = m
            log(f"  midi {style} split={split}: {m}")
        out["status_after"] = await page.text_content("#status")
        out["console"]["first"] = _noise(msgs)
        await page.close()
        # --- second visit: from the cache, then the CPU backend
        page, msgs = await open_page(ctx, url, log)
        out["button_second"] = await page.text_content("#load")
        ready = await timed_load(page)
        out["ready_cached"] = ready
        log(f"second visit: from {ready['from']}, {ready['load_s']:.1f} s")
        await page.close()
        page, msgs2 = await open_page(ctx, url, log)
        ready = await timed_load(page, "wasm")
        res = await timed_play(page, CONTRAST["confident"], "readout", max_new)
        out["wasm"] = {"ready": ready, "run": check_run(res, cfgs["readout"], cal)}
        log(f"{ready['ep']}, isolated: {ready['threads']} threads, {out['wasm']['run']['tok_s']:.1f} tok/s")
        out["console"]["second"] = _noise(msgs + msgs2)
        await page.close()
        # --- a host without cross-origin isolation (a new origin: downloads again)
        page, msgs = await open_page(ctx, url_open, log)
        ready = await timed_load(page, "wasm")
        res = await timed_play(page, CONTRAST["confident"], "readout", max_new)
        rec = await timed_play(page, CONTRAST["recall"], "readout", 8)
        out["wasm_open"] = {"ready": ready, "run": check_run(res, cfgs["readout"], cal),
                            "prefill_s": rec["trace"]["end"]["prefill_s"],
                            "n_prompt": len(rec["trace"]["header"]["prompt_ids"])}
        log(f"{ready['ep']}, not isolated: {ready['threads']} threads, isolated {ready['crossOriginIsolated']}, "
            f"{out['wasm_open']['run']['tok_s']:.1f} tok/s, recall prefill {out['wasm_open']['prefill_s']:.1f} s")
        await page.close()
        page, msgs2 = await open_page(ctx, url_open, log)
        ready = await timed_load(page)
        res = await timed_play(page, CONTRAST["confident"], "ambient", max_new)
        out["webgpu_open"] = {"ready": ready, "run": check_run(res, cfgs["ambient"], cal)}
        log(f"webgpu, not isolated: {ready['ep']}, {out['webgpu_open']['run']['tok_s']:.1f} tok/s")
        out["console"]["open"] = _noise(msgs + msgs2)
        await ctx.close()
    return out


def table(r: dict, max_new: int) -> str:
    rf, rc = r["ready_first"], r["ready_cached"]
    lines = ["# The site in headless Chrome (web/index.html)", "",
             f"`python -m sonify.site_check`, {max_new} tokens per prompt, played live through `window.site`.", "",
             "## Live", "",
             "slots: worst difference between the browser's playback times and `features.token_onsets` (clock), "
             "relative to the first token. starts: worst difference between when each token's block starts "
             "(AudioContext time) and its slot, relative to the first; under one engine block "
             f"({r['live'][next(iter(r['live']))]['block_s'] * 1000:.2f} ms) means each sounds in the block of its slot. "
             "engine: tokens where the worklet played the same thing (notes, levels, chords, quotes) as Python's "
             "`render_trace(mode=\"played\")` of the same trace.", "",
             "| style / prompt | played | shown | in order | slots | starts | engine | wall | text |",
             "|---|---:|---:|---|---:|---:|---:|---:|---|"]
    for k, c in r["live"].items():
        lines.append(f"| {k} | {c['n_played']}/{c['n_records']} | {c['n_shown']} | {'yes' if c['order_ok'] else 'NO'} "
                     f"| {c['sched_err']:.0e} s | {c['start_err'] * 1000:.2f} ms | {c['events_same']}/{c['events_py']} "
                     f"| {c['seconds']:.1f} s | {json.dumps(c['text'][:40], ensure_ascii=False)} |")
    s = r["stop"]
    w, wo, go = r["wasm"], r["wasm_open"], r["webgpu_open"]
    lines += ["", "## Stop, cache, backends", "",
              f"- Stop 6 s into a 256-token ambient answer: halted {s['halted']}, stop reason `{s['stop_reason']}`, "
              f"{s['n_played']} of {s['n_records']} records played and {s['n_shown']} shown, {s['late']} with a "
              f"playback time after the release; the run ended {s['ms'] / 1000:.1f} s after Stop (release, then "
              "heard). Status after: " + json.dumps(r["status_after"]) + ".",
              f"- First visit: button \"{r['button_first']}\"; {rf['ep']}, model from {rf['from']}, stored "
              f"{rf['stored']}, ready in {rf['load_s']:.1f} s (localhost download {rf['fetch_ms'] / 1000:.1f} s, "
              f"session {rf['session_ms'] / 1000:.1f} s, warm-up {rf['warm_ms'] / 1000:.1f} s).",
              f"- Second visit: button \"{r['button_second']}\"; model from {rc['from']}, ready in "
              f"{rc['load_s']:.1f} s (read {rc['fetch_ms'] / 1000:.1f} s).",
              f"- WASM, cross-origin isolated ({w['ready']['ep']}): {w['ready']['threads']} threads, "
              f"{w['run']['tok_s']:.1f} tokens/s.",
              f"- WASM, not isolated (no COOP/COEP headers; {wo['ready']['ep']}): {wo['ready']['threads']} thread, "
              f"{wo['run']['tok_s']:.1f} tokens/s; a {wo['n_prompt']}-token prompt prefills in {wo['prefill_s']:.1f} s.",
              f"- WebGPU, not isolated: {go['ready']['ep']}, {go['run']['tok_s']:.1f} tokens/s.",
              "", "## MIDI out", "",
              "The recall prompt through a stand-in MIDI port that records each message. lag: when the token's text "
              "showed (the animation frame after its sound) minus its melody note-on's timestamp; ahead: how long "
              "before its timestamp each message was sent (negative = late); stuck: notes never released. "
              "Built-in sound off sets the output gain to the value shown.", "",
              "| style | channels | messages | note-ons | CCs | melody notes | lag median / max | ahead, least | late | stuck | recalls | gain off |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, m in r["midi"].items():
        style, layout = k.split(", ")
        lines.append(f"| {style} | {layout}: {m['channels']} | {m['n_sent']} | {m['n_on']} | {m['n_cc']} "
                     f"| {m['melody_found']}/{m['melody_tokens']} | {m['lag_ms_median']:.1f} / {m['lag_ms_max']:.1f} ms "
                     f"| {m['lead_ms_min']:.1f} ms | {m['late']} | {m['stuck']} | {m['recalls']} | {m['muted_gain']:.3f} |")
    lines += ["", "## Console", ""]
    for k, v in r["console"].items():
        lines.append(f"- {k}: " + ("clean" if not v else "; ".join(x[:160] for x in v)))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sonify.site_check", description=__doc__.split("\n")[0])
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--names", nargs="*", default=list(CONTRAST))
    args = p.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from . import web

    web.build_model_dir(config.load(), "q8")
    srv = web.make_server(0, quiet=True)
    srv_open = web.make_server(0, quiet=True, isolate=False)
    for s in (srv, srv_open):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://localhost:{srv.server_address[1]}/index.html"
    url_open = f"http://localhost:{srv_open.server_address[1]}/index.html"
    profile = tempfile.mkdtemp(prefix="sonify-site-check-")
    try:
        res = asyncio.run(run_checks(url, url_open, args.max_new, profile, args.names))
    finally:
        shutil.rmtree(profile, ignore_errors=True)
        srv.shutdown()
        srv_open.shutdown()
    md = table(res, args.max_new)
    dest = config.PROJECT_DIR / "examples" / "web-q8"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "site.md").write_text(md)
    (dest / "site.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
