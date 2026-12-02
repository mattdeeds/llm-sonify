"""The browser version, locally: `sonify web` builds web/model/ (manifest,
tokenizer, a link to the ONNX graph) and serves web/ with the headers that
onnxruntime-web's WASM threads need (cross-origin isolation). `sonify site`
writes the copy to deploy.

    sonify web [--port 8000] [--quant q8]      then open http://localhost:8000/ (the site)
                                               or /bench.html (the developer page)
    sonify site --out DIR [--model-url URL]    the deployable site

See docs/plan.md, "Browser version".
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import math
import os
import shutil
from pathlib import Path

from . import config
from .config import PROJECT_DIR, variant

WEB_DIR = PROJECT_DIR / "web"
MODEL_DIR = WEB_DIR / "model"


def build_model_dir(cfg: dict, quant: str = "q8") -> dict:
    """Write web/model/: manifest.json, the tokenizer files and a symlink to
    onnx/<model>.<quant>.onnx. Returns the manifest."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, GenerationConfig

    from .capture import eos_ids
    from .onnx_model import LAYER_OUTPUTS, VECTOR_OUTPUTS, paths

    mid = cfg["model"]["id"]
    graph, meta_path = paths(mid, quant)
    if not graph.exists():
        raise FileNotFoundError(f"no ONNX export at {graph}; run `sonify export-onnx`")
    meta = json.loads(meta_path.read_text())
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(hf_hub_download(mid, name), MODEL_DIR / name)
    link = MODEL_DIR / f"model.{quant}.onnx"
    link.unlink(missing_ok=True)
    link.symlink_to(os.path.relpath(graph, MODEL_DIR))
    st = graph.stat()
    tok = AutoTokenizer.from_pretrained(mid)
    capture = dict(cfg["capture"])
    manifest = {
        "model": mid,
        "variant": variant({**cfg, "model": {**cfg["model"], "onnx": quant}}),
        "model_file": link.name,
        # The page keeps the graph in the Cache API under this URL: a new
        # export gets a new URL, so a stale copy is never used.
        "model_url": f"{link.name}?v={st.st_size}-{int(st.st_mtime)}",
        "model_bytes": st.st_size,
        "tokenizer": "tokenizer.json",
        "tokenizer_config": "tokenizer_config.json",
        "prompt_format": cfg["model"]["prompt_format"],
        "eos_ids": sorted(eos_ids(tok, GenerationConfig.from_pretrained(mid))),
        "capture": capture,
        "layer_outputs": list(LAYER_OUTPUTS),
        "vector_outputs": list(VECTOR_OUTPUTS),
        **{k: meta[k] for k in ("n_layers", "n_heads", "n_kv_heads", "head_dim", "hidden_size", "vocab_size",
                                "massive_dims", "far_tokens", "drift_depth", "drift_layer", "inputs", "outputs")},
    }
    (MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    bundle = sound_bundle(mid, meta["n_layers"], manifest["variant"])
    (MODEL_DIR / "sound.json").write_text(json.dumps(bundle))
    return manifest


SITE_FILES = ["index.html", "js/engine.js", "js/capture.js", "js/site.js"]
HEADERS = ("/*\n"
           "  Cross-Origin-Opener-Policy: same-origin\n"
           "  Cross-Origin-Embedder-Policy: require-corp\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def build_site(cfg: dict, out_dir: str | Path, model_url: str | None = None, quant: str = "q8") -> dict:
    """The site to deploy, in out_dir: the page and its scripts (no bench,
    no tests), model/ with the manifest, tokenizer and sound bundle, and
    _headers (Cloudflare Pages / Netlify syntax) with the cross-origin
    isolation headers WASM threads need. model_url: where the graph is
    served (e.g. a Hugging Face file pinned to a commit); without it the
    graph is copied into model/ with its hash in the URL. Writes only these
    files; anything else in out_dir stays."""
    man = build_model_dir(cfg, quant)
    graph = (MODEL_DIR / man["model_file"]).resolve()
    out = Path(out_dir)
    for rel in SITE_FILES + [f"js/sound/{p.name}" for p in sorted((WEB_DIR / "js" / "sound").glob("*.js"))]:
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WEB_DIR / rel, dest)
    (out / "model").mkdir(parents=True, exist_ok=True)
    for name in ("sound.json", man["tokenizer"], man["tokenizer_config"]):
        shutil.copyfile(MODEL_DIR / name, out / "model" / name)
    man = {**man, "model_sha256": sha256(graph)}
    if model_url:
        man["model_url"] = model_url
    else:
        shutil.copyfile(graph, out / "model" / man["model_file"])
        man["model_url"] = f"{man['model_file']}?v={man['model_sha256'][:16]}"
    (out / "model" / "manifest.json").write_text(json.dumps(man, indent=1))
    (out / "_headers").write_text(HEADERS)
    return man


def sound_bundle(model_id: str, n_layers: int, trace_variant: str | None = None) -> dict:
    """What the JS sound engines need (web/js/sound/): both styles' merged
    config, the layer bands, the calibration reduced to what the Normalizer
    reads (per-layer median/IQR, the reach trend, each pre-signal's sorted
    calibration values), numpy's noise for each accent click, and the
    limiter's initial filter state."""
    import numpy as np
    from scipy.signal import lfilter_zi

    from .bands import layer_bands
    from .features import Calibration, Normalizer

    styles = {s: config.load(style=s) for s in config.STYLES}
    base = styles["readout"]
    for name, c in styles.items():
        for key in ("features", "layers"):
            if c[key] != base[key]:
                raise ValueError(f"style {name} changes [{key}]; the browser shares one Normalizer")
    cal = Calibration.load(model_id, variant=config.calibration_variant(trace_variant, base))
    norm = Normalizer(cal, base, n_layers)
    med, iqr = cal.layer_stats("layer_delta")
    emed, eiqr = cal.layer_stats("attn_entropy")
    src = base["features"]["reach_source"]
    a, b, sc = cal.reach_trend(src)

    c, acc, sr = base["chord"], base["accent"], int(base["synth"]["sample_rate"])
    nclick = int(acc["click_ms"] * sr / 1000)
    clicks = {}
    for deg in range(len(c["scale"]) * int(c["octaves"]) + 1):
        octv, step = divmod(deg, len(c["scale"]))
        note = float(c["base_note"]) + 12.0 * octv + float(c["scale"][step]) + 12.0 * float(acc["octave"])
        seed = int(note * 100)
        clicks[str(seed)] = np.random.default_rng(seed).standard_normal(nclick).tolist()
    zi = {}
    for name, cfg in styles.items():
        m = cfg["master"]
        k = math.exp(-1.0 / (m["release_ms"] * int(cfg["synth"]["sample_rate"]) / 1000))
        zi[name] = float(lfilter_zi(np.array([1.0 - k]), np.array([1.0, -k]))[0])
    return {
        "styles": styles,
        "bands": [list(x) for x in layer_bands(base, n_layers)],
        "calibration": {
            "model": model_id, "massive_dims": cal.meta["massive_dims"],
            "layer_delta": {"med": med.tolist(), "iqr": iqr.tolist()},
            "attn_entropy": {"med": emed.tolist(), "iqr": eiqr.tolist()},
            "reach": {"source": src, "a": a.tolist(), "b": b.tolist(), "s": sc.tolist()},
            "ref": {k: v.tolist() for k, v in norm.ref.items()},
        },
        "clicks": clicks,
        "limiter_zi": zi,
    }


class _Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".json": "application/json"}

    def end_headers(self):
        # Cross-origin isolation (SharedArrayBuffer, so WASM can use threads).
        if getattr(self.server, "isolate", True):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)


def make_server(port: int = 8000, quiet: bool = False, isolate: bool = True,
                directory: str | os.PathLike = WEB_DIR) -> http.server.ThreadingHTTPServer:
    """isolate=False leaves out the cross-origin isolation headers (as on a
    host that can't set them: WASM then runs on one thread)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(_Handler, directory=str(directory)))
    srv.quiet = quiet
    srv.isolate = isolate
    return srv


def main(cfg: dict, port: int = 8000, quant: str = "q8") -> int:
    m = build_model_dir(cfg, quant)
    srv = make_server(port)
    print(f"web/model/: {m['model_file']} ({m['model_bytes'] / 1e6:.0f} MB), tokenizer, manifest")
    print(f"serving web/ at http://localhost:{srv.server_address[1]}/  (the site; /bench.html: the bench)  "
          "(Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
