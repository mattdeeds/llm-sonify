"""Live mode: generate and play at once.

    sonify "prompt" --live        play one prompt, then exit after the tail
    sonify live                   type prompts; the model stays loaded

The model runs in a child process (its Python-level work would otherwise hold
the GIL and starve the audio callback) and streams records over a queue. The
main process normalizes each record as it arrives, gives it a playback time
and schedules it on the same Player that renders offline, so live and offline
sound the same. The audio callback renders blocks. A dispatcher thread sends
OSC and prints each token when its block reaches the DAC, so text, OSC and
sound line up.

Pacing ([live].pace):
  clock  tokens play at [playback].tokens_per_sec after a sweep through the
         prompt, as offline. Generation runs ahead and queues; if it falls
         behind, the clock waits for the next token instead of bunching up.
  real   each token plays as soon as it is generated (plus lead_ms).

Each played record gets `t_play` (seconds from when the prompt was sent), so
`sonify render trace.jsonl --timing played` re-renders what was heard.
"""
from __future__ import annotations

import gc
import heapq
import itertools
import math
import multiprocessing as mp
import queue
import signal
import sys
import threading
import time
import traceback
import warnings
from collections import deque
from pathlib import Path

import numpy as np

from . import config
from .bands import layer_bands
from .features import Calibration, Normalizer, playback_rate
from .phrasing import rest_tokens
from .synth import Player


# ------------------------------------------------------------ generation
class _Stop(Exception):
    pass


def _worker(cfg: dict, jobs, out, stop) -> None:
    """Child process: load the model, then capture each prompt from `jobs`,
    streaming ("header", h), ("rec", r)..., ("end", {...}) to `out`."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the parent's to handle
    import logging
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    try:
        import torch
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()

        if int(cfg["live"]["torch_threads"]) > 0:
            torch.set_num_threads(int(cfg["live"]["torch_threads"]))
        from .capture import make_capturer

        cap = make_capturer(cfg)
        # The first forward with the KV cache and attention weights takes ~1 s
        # and loads every core: do it now, not while the audio is playing.
        cap.run("Hello", max_new_tokens=2)
        # A full GC over this process's heap (torch, transformers, tokenizer)
        # takes ~0.8 s and would land at some random token. Freeze it now.
        gc.collect()
        gc.freeze()
        out.put(("ready", {"n_layers": cap.n_layers, "massive_dims": cap.massive_dims,
                           "threads": torch.get_num_threads()}))
    except Exception:
        out.put(("error", traceback.format_exc()))
        return
    while (prompt := jobs.get()) is not None:
        stop.clear()
        header = {}

        def on_header(h):
            header.update(h)
            out.put(("header", h))
            # prompt records start at the 3rd token: show the first two as text
            skip = cfg["playback"]["prompt"] != "sweep"
            out.put(("prefix", h["prompt"] if skip else cap.tok.decode(h["prompt_ids"][:2])))

        def on_record(r):
            out.put(("rec", r))
            if stop.is_set():
                raise _Stop

        try:
            tr = cap.run(prompt, on_record=on_record, on_header=on_header)
            out.put(("end", {"header": tr["header"], "end": tr["end"]}))
        except _Stop:
            out.put(("end", {"header": header, "end": {"type": "end", "stop_reason": "stopped"}}))
        except Exception:
            out.put(("error", traceback.format_exc()))


# --------------------------------------------------------------- display
_PALETTE = (34, 70, 178, 208, 196)  # xterm-256: green, yellow-green, yellow, orange, red


class Printer:
    """Prints tokens as they are heard: colour = entropy, bold = surprisal
    accent, underline = recall (reach > 0.8), prompt tokens dim."""

    LEGEND = ("colour = entropy (green sure .. red unsure), bold = surprise accent, "
              "underline = recall (reach > 0.8)")

    def __init__(self, color: bool):
        self.color = color and sys.stdout.isatty()

    def token(self, rec: dict, ctrl: dict, played: dict) -> None:
        text = rec["text"]
        if self.color:
            if rec["phase"] == "prompt":
                text = f"\033[2m{text}\033[0m"
            else:
                c = _PALETTE[min(len(_PALETTE) - 1, int(ctrl["entropy"] * len(_PALETTE)))]
                style = ("1;" if played["accent"] else "") + ("4;" if ctrl.get("reach", 0) > 0.8 else "")
                text = f"\033[{style}38;5;{c}m{text}\033[0m"
        sys.stdout.write(text)
        sys.stdout.flush()

    def note(self, text: str) -> None:
        sys.stdout.write(f"\033[2m{text}\033[0m" if self.color else text)
        sys.stdout.flush()


# ------------------------------------------------------------------ live
class Live:
    def __init__(self, cfg: dict, record: bool = False, log=print):
        self.cfg, self.lc, self.pc = cfg, cfg["live"], cfg["playback"]
        self.log = log
        self.record = record
        self.recorded: list[np.ndarray] = []
        self.cmds: deque = deque()               # main thread -> audio callback
        self.events: queue.SimpleQueue = queue.SimpleQueue()  # callback -> dispatcher, (dac time, kind, payload)
        self.shown: queue.SimpleQueue = queue.SimpleQueue()   # dispatcher -> main thread (printing)
        self.underflows = 0
        self.n_out = 0            # frames sent to the device
        self.fade_s = 0.15        # master fade in at stream start, out at close (device start/stop transients)
        self.closing_at: int | None = None
        self.loads: list[float] = []
        self.cb_error: str | None = None
        self.printer = Printer(bool(self.lc["color"]))
        self.stream = None
        self.proc = None

    # ---------------------------------------------------------- setup
    def open(self) -> None:
        cfg, lc = self.cfg, self.lc
        sys.setswitchinterval(0.001)  # the callback waits less for the GIL
        ctx = mp.get_context("spawn")
        self.jobs, self.msgs, self.stop_ev = ctx.Queue(), ctx.Queue(), ctx.Event()
        self.proc = ctx.Process(target=_worker, args=(cfg, self.jobs, self.msgs, self.stop_ev), daemon=True)
        self.log(f"loading {cfg['model']['id']} ...")
        t0 = time.perf_counter()
        self.proc.start()
        msg = None
        while msg is None:  # _get raises if the child dies while loading
            msg = self._get(timeout=0.5)
        kind, info = msg
        if kind != "ready":
            raise RuntimeError(f"generation process failed:\n{info}")
        self.n_layers = info["n_layers"]
        cal = Calibration.load(cfg["model"]["id"], variant=config.calibration_variant(config.variant(cfg), cfg))
        if info["massive_dims"] != cal.meta["massive_dims"]:
            warnings.warn(f"model massive dims {info['massive_dims']} differ from calibration's "
                          f"{cal.meta['massive_dims']}; run `sonify calibrate`")
        self.normalize = Normalizer(cal, cfg, self.n_layers)
        self.player = Player(cfg, len(layer_bands(cfg, self.n_layers)), self.normalize.ref.keys())
        self.player.on_event = self._on_event
        self.player.eng.warm()
        self._harmony_sent = None
        self.sr, self.N = self.player.sr, self.player.N
        warm = Player(cfg, len(layer_bands(cfg, self.n_layers)), self.normalize.ref.keys())
        for _ in range(8):  # first calls are slow (allocations, lazy init): not in the callback
            warm.block()

        import sounddevice as sd

        bs = int(lc["blocksize"])
        if bs % self.N:
            raise ValueError(f"[live].blocksize {bs} must be a multiple of [synth].block {self.N}")
        dev = lc["audio_device"]
        dev = None if dev in ("", None) else int(dev) if str(dev).isdigit() else dev
        self.stream = sd.OutputStream(samplerate=self.sr, channels=2, dtype="float32", blocksize=bs,
                                      latency=float(lc["latency_s"]), device=dev, callback=self._callback)
        self.device_name = sd.query_devices(self.stream.device)["name"]

        self.osc = None
        oc = lc["osc"]
        if oc["enabled"]:
            from pythonosc.udp_client import SimpleUDPClient
            self.osc = SimpleUDPClient(oc["host"], int(oc["port"]))
            self.prefix = oc["prefix"].rstrip("/")
        self.dispatcher = threading.Thread(target=self._dispatch, daemon=True)
        self.dispatcher.start()
        # The cyclic GC would otherwise run inside the audio callback now and
        # then (a 50-100 ms stall). Freeze what exists; play() turns it off.
        gc.collect()
        gc.freeze()
        osc = f", OSC -> {oc['host']}:{oc['port']}{self.prefix}/..." if self.osc else ""
        self.log(f"ready in {time.perf_counter() - t0:.1f} s ({info['threads']} torch threads); "
                 f"audio -> {self.device_name} at {self.sr} Hz, latency "
                 f"{self.stream.latency * 1000:.0f} ms{osc}")

    def close(self) -> None:
        self.events.put(None)
        if self.stream is not None:
            if self.stream.active:
                self.closing_at = self.n_out
                time.sleep(self.fade_s + self.stream.latency + 0.05)
            if getattr(self, "dispatcher", None):
                self.dispatcher.join(1.0)
            self.stream.stop()
            self.stream.close()
        if self.proc is not None and self.proc.is_alive():
            self.jobs.put(None)
            self.proc.join(3)
            if self.proc.is_alive():
                self.proc.terminate()

    def _get(self, timeout: float | None = None):
        """Next message from the generation process; None on timeout."""
        try:
            return self.msgs.get(timeout=timeout)
        except queue.Empty:
            if not self.proc.is_alive():
                raise RuntimeError(f"generation process exited (code {self.proc.exitcode})") from None
            return None

    # ---------------------------------------------------- audio thread
    def _callback(self, outdata, frames, time_info, status) -> None:
        t_start = time.perf_counter()
        if status.output_underflow:
            self.underflows += 1
        try:
            while self.cmds:
                self.cmds.popleft()()
            dac = time_info.outputBufferDacTime or (time_info.currentTime + self.stream.latency)
            N, pl = self.N, self.player
            for j in range(frames // N):
                self._dac = dac + j * N / self.sr
                blk = pl.block()
                outdata[j * N:(j + 1) * N] = blk
                if self.record:
                    self.recorded.append(blk)
            self.events.put((dac + frames / self.sr, "ctl", pl.ctrl))
            nf = self.fade_s * self.sr
            i = self.n_out + np.arange(frames)
            if self.n_out < nf or self.closing_at is not None:
                g = np.minimum(1.0, i / nf)
                if self.closing_at is not None:
                    g = g * np.clip(1.0 - (i - self.closing_at) / nf, 0.0, 1.0)
                outdata *= g[:, None]
            self.n_out += frames
        except Exception:
            outdata.fill(0)
            self.cb_error = traceback.format_exc()
            import sounddevice as sd
            raise sd.CallbackAbort
        self.loads.append((time.perf_counter() - t_start) * self.sr / frames)

    def _on_event(self, kind: str, payload) -> None:  # called from Player.block, in the callback
        self.events.put((self._dac, kind, payload))
        if kind == "token" and payload[2].get("recall"):  # ambient: a quote starts after its token
            self.events.put((self._dac + payload[2]["recall"][3], "recall", payload[2]["recall"]))

    # ------------------------------------------------- dispatcher thread
    def _stream_time(self) -> float:
        try:
            return self.stream.time if self.stream.active else math.inf
        except Exception:
            return math.inf

    def _dispatch(self) -> None:
        """Handle each event when its sound reaches the DAC. Events arrive in
        render order, but a recall quote is due after the next tokens'
        events may arrive, so they wait in a heap by DAC time."""
        heap: list = []
        seq = itertools.count()
        while True:
            wait = heap[0][0] - self._stream_time() if heap else None
            if wait is None or wait > 0:
                try:
                    item = self.events.get(timeout=None if wait is None else min(wait, 1.0))
                except queue.Empty:
                    continue  # the first in the heap is due now
                if item is None:
                    return
                heapq.heappush(heap, (item[0], next(seq), item[1], item[2]))
                continue
            _, _, kind, payload = heapq.heappop(heap)
            try:
                self._handle(kind, payload)
            except OSError:
                pass  # nobody listening is fine

    def _handle(self, kind: str, payload) -> None:
        p = self.prefix if self.osc else ""
        if kind == "token":
            self.shown.put(payload)
            self._osc_token(*payload)
        elif not self.osc:
            return
        elif kind == "ctl":
            for name, v in payload.items():
                self.osc.send_message(f"{p}/ctl/{name}", float(v))
        elif kind == "recall":
            note, level, k, _ = payload
            self.osc.send_message(f"{p}/recall", [float(note), float(level), int(k) - 2])  # k-2: the source's index
        elif kind == "msg":
            if payload[0] == "start":
                self._harmony_sent = None
            self.osc.send_message(f"{p}/{payload[0]}", payload[1])

    def _osc_token(self, rec: dict, ctrl: dict, played: dict) -> None:
        if not self.osc:
            return
        p = self.prefix
        melody = played.get("melody")
        self.osc.send_message(f"{p}/token", [
            int(rec["i"]), rec["text"], int(rec["phase"] == "prompt"),
            float(-1.0 if melody is None else melody),  # -1: this token plays no note (ambient)
            float(rec["p"]), float(ctrl["entropy"]), float(ctrl["surprisal"]), float(ctrl["accent"]),
            float(ctrl["drift"]), float(ctrl.get("reach", 0.0))])
        self.osc.send_message(f"{p}/chord", [float(x) for note, amp, _ in played["notes"] for x in (note, amp)])
        if played["accent"]:
            note, level = played["accent"]
            self.osc.send_message(f"{p}/accent", [float(level), float(note)])
        if "pad" not in played:
            return
        # ambient: the melody note, and the harmony when it changes (and at each prompt's first token)
        if melody is not None:
            self.osc.send_message(f"{p}/melody", [float(melody), float(played["level"]), played["weight"],
                                                  float(played["hold"] or 0.0)])
        h = (played["chord"], played["key"], tuple(played["pad"]))
        if played["change"] or h != self._harmony_sent:
            self.osc.send_message(f"{p}/harmony", [played["chord"], played["change"] or "start", float(played["key"]),
                                                   *(float(n) for n in played["pad"])])
            self._harmony_sent = h

    # ------------------------------------------------------ one prompt
    def play(self, prompt: str, tail: bool = True) -> dict:
        """Generate and play one prompt. Returns its trace (records that were
        played carry t_play). tail=False returns once the last chord is
        released, leaving the echo to ring under the next prompt."""
        pl, lc, pc = self.player, self.lc, self.pc
        lead = float(lc["lead_ms"]) / 1000.0
        rate = playback_rate(self.cfg)
        real = lc["pace"] == "real"
        if lc["pace"] not in ("clock", "real"):
            raise ValueError(f"[live].pace must be clock or real, not {lc['pace']!r}")
        sweep = pc["prompt"] == "sweep"

        gc.disable()  # no GC pauses in the callback while a prompt plays
        t_sent = pl.t
        self.jobs.put(prompt)
        if not self.stream.active:
            self.stream.start()
        self.events.put((0.0, "msg", ("start", prompt)))

        header, end, records = None, None, []
        slot = None          # earliest time for the next token
        last = None          # onset of the last scheduled token
        offset = None        # real pace: playback time - capture time
        n_prompt, first_gen = 0, True
        release_at = None
        stopped = False

        def schedule(at, rec, ctrl, first):
            if first:
                self.cmds.append(lambda: pl.resume(at))
            self.cmds.append(lambda: pl.token(at, rec, ctrl))

        def handle(msg):
            nonlocal header, end, slot, last, offset, n_prompt, first_gen, release_at
            kind, data = msg
            if kind == "error":
                raise RuntimeError(f"generation failed:\n{data}")
            if kind == "header":
                header = data
                n_prompt = max(1, len(data["prompt_ids"]) - 2)
                return
            if kind == "prefix":
                self.printer.note(data)
                return
            if kind == "end":
                header = data["header"] or header
                end = data["end"]
                if release_at is None:
                    release_at = (last + 1.0 / rate) if last is not None else pl.t + lead
                    self.cmds.append(lambda: pl.release(release_at, final=True))
                return
            rec = data
            records.append(rec)
            if stopped or (rec["phase"] == "prompt" and not sweep):
                return
            ctrl = {k: float(v[0]) for k, v in self.normalize([rec]).items()}
            now = pl.t + lead
            if rec["phase"] == "prompt":
                at = max(slot if slot is not None else now, now)
                slot = at + float(pc["sweep_s"]) / n_prompt
            else:
                if first_gen and slot is not None and sweep and records[0]["phase"] == "prompt":
                    slot += float(pc["sweep_gap_s"])
                if real:
                    base = max(slot if slot is not None else now, now)
                    if offset is None:
                        offset = base - rec["t"]
                    at = max(rec["t"] + offset, now, (last or 0.0) + float(lc["min_gap_ms"]) / 1000.0)
                else:
                    at = max(slot if slot is not None else now, now)
                    slot = at + (1.0 + rest_tokens(rec["text"], pc)) / rate
                first_gen = False
            rec["t_play"] = at - t_sent
            schedule(at, rec, ctrl, last is None)
            last = at

        def drain_shown():
            while True:
                try:
                    rec, ctrl, played = self.shown.get_nowait()
                except queue.Empty:
                    return
                self.printer.token(rec, ctrl, played)

        def finished():
            if end is None or release_at is None:
                return False
            return pl.t >= release_at + (float(pc["tail_s"]) if tail else 0.0)

        while True:
            try:
                if self.cb_error:
                    raise RuntimeError(f"audio callback failed:\n{self.cb_error}")
                msg = self._get(timeout=0.01)
                while msg is not None:
                    handle(msg)
                    msg = self._get(timeout=0) if not self.msgs.empty() else None
                drain_shown()
                if finished():
                    break
            except KeyboardInterrupt:
                if stopped:
                    raise
                stopped = True  # stop generating, silence what is queued, let the echo ring
                self.stop_ev.set()
                release_at = pl.t + lead
                self.cmds.append(lambda: pl.stop(release_at))
                self.cmds.append(lambda: pl.release(release_at, final=True))
                for r in records:
                    if r.get("t_play", -1) + t_sent >= release_at:
                        r.pop("t_play")
        # let the last block reach the speakers before reporting
        t_wait = time.perf_counter() + self.stream.latency + float(lc["blocksize"]) / self.sr + 0.05
        while time.perf_counter() < t_wait:
            drain_shown()
            time.sleep(0.01)
        drain_shown()
        self.events.put((0.0, "msg", ("end", (end or {}).get("stop_reason", "stopped"))))
        gc.freeze()  # not collect(): a full collection now would stall the callback mid-tail
        gc.enable()

        if stopped:
            self.printer.note("  [stopped]")
        n_gen = sum(r["phase"] == "gen" for r in records)
        played = [r for r in records if "t_play" in r]
        gen_s = (end or {}).get("total_s") or (records[-1]["t"] if records else 0.0)
        end = dict(end or {})
        end.setdefault("n_gen", n_gen)
        end.setdefault("text", "".join(r["text"] for r in records if r["phase"] == "gen"))
        end["play"] = {"release": release_at - t_sent, "pace": lc["pace"], "tokens_per_sec": rate,
                       "t_sent": t_sent, "device": self.device_name, "style": self.cfg.get("style", "readout")}
        load = np.array(self.loads[-int(max(1, (pl.t - t_sent) * self.sr / int(lc["blocksize"]))):] or [0.0])
        self.printer.note(
            f"\n  [{n_gen} tokens generated in {gen_s:.1f} s ({n_gen / max(gen_s, 1e-9):.0f}/s), "
            f"{len(played)} played over {release_at - t_sent:.1f} s; audio load mean {load.mean():.0%} "
            f"max {load.max():.0%}, {self.underflows} underflows]\n")
        return {"header": header, "records": records, "end": end}

    def recording(self) -> np.ndarray:
        return np.concatenate(self.recorded) if self.recorded else np.zeros((0, 2))


# ------------------------------------------------------------------- cli
def _trace_path(args, prompt: str, n: int | None = None) -> Path:
    from .cli import _slug
    from .config import PROJECT_DIR

    if getattr(args, "out", None) and n is None:
        return Path(args.out).with_suffix(".jsonl")
    name = _slug(prompt) if n is None else f"{n:03d}_{_slug(prompt)}"
    return PROJECT_DIR / "out" / "live" / f"{name}.jsonl"


def main(cfg: dict, args) -> int:
    """sonify "prompt" --live: play one prompt, wait for the tail, exit."""
    from .capture import save_trace
    from .synth import write_wav

    live = Live(cfg, record=bool(args.out))
    try:
        live.open()
        live.printer.note(Printer.LEGEND + "\n\n")
        trace = live.play(args.prompt, tail=True)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    finally:
        live.close()
    path = save_trace(trace, _trace_path(args, args.prompt))
    print(f"trace -> {path}")
    if args.out:
        audio = live.recording()
        write_wav(args.out, audio, live.sr)
        print(f"recording -> {args.out} ({len(audio) / live.sr:.1f} s)")
    if args.plot:
        from .plot import plot_render
        from .synth import render_trace

        audio, info = render_trace(trace, cfg, mode="played")
        png = path.with_suffix(".png")
        plot_render(trace, audio, info, png)
        print(f"plot -> {png}")
    return 0


def repl(cfg: dict, args) -> int:
    """sonify live: type prompts, hear them; the model stays loaded."""
    from .capture import save_trace
    from .synth import write_wav

    live = Live(cfg, record=bool(args.out))
    try:
        live.open()
    except KeyboardInterrupt:
        live.close()
        return 130
    print("Type a prompt and press Enter (\\n for a newline). Ctrl-C stops the answer, Ctrl-D quits.")
    live.printer.note(Printer.LEGEND + "\n")
    n = 0
    try:
        while True:
            try:
                line = input("\n> ")
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                break
            prompt = line.replace("\\n", "\n")
            if not prompt.strip():
                continue
            n += 1
            trace = live.play(prompt, tail=False)
            save_trace(trace, _trace_path(args, prompt, n))
    finally:
        live.close()
    if args.out and live.recorded:
        audio = live.recording()
        write_wav(args.out, audio, live.sr)
        print(f"session recording -> {args.out} ({len(audio) / live.sr:.1f} s)")
    print(f"traces in {_trace_path(args, 'x', 0).parent}")
    return 0
