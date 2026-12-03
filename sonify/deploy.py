"""Deploy the browser version: the graph on Hugging Face, the site on
Cloudflare Pages (its _headers make it cross-origin isolated, so WASM gets
threads), served at https://sonify.mattdeeds.com.

    hf auth login; wrangler login                 once
    python -m sonify.deploy [--dry-run]

1. <hf user>/llm-sonify-qwen3-0.6b-onnx (model repo): model.q8.onnx, a model
   card, Qwen3-0.6B's LICENSE. The graph is uploaded only if the repo's copy
   has a different sha256.
2. The site (web.build_site) with the graph's URL pinned to the commit that
   last changed it: a new graph gets a new URL, so visitors' stored copies
   are replaced, and an unchanged one keeps its URL (no new download).
3. `wrangler pages deploy` to the Pages project llm-sonify (created if
   missing), production branch main.

The custom domain was set up once (2026-12-02): sonify.mattdeeds.com added
to the Pages project's domains, and a proxied CNAME sonify -> the project's
pages.dev host in the mattdeeds.com zone.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import config, web

MODEL_REPO = "llm-sonify-qwen3-0.6b-onnx"
PAGES_PROJECT = "llm-sonify"
SITE_URL = "https://sonify.mattdeeds.com"
REPO_URL = "https://github.com/mattdeeds/llm-sonify"  # the source, linked from the page's footer


def model_card() -> str:
    return f"""---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: onnx
tags:
  - onnx
  - onnxruntime-web
  - sonification
  - interpretability
---

# Qwen3-0.6B: one forward step with trace features (ONNX, 8-bit)

The graph behind [llm-sonify]({SITE_URL}), which plays a language model's internals as sound while
it writes. It is Qwen3-0.6B's forward step with an explicit KV cache, plus the per-token
measurements the sonification reads, computed inside the graph. Ready-made browser builds of Qwen3
output only logits, and their fused attention never produces the attention weights these
measurements summarize.

- Weights: 8-bit (`MatMulNBits`, blocks of 128), the embedding shared with the LM head; 622 MB.
- Runs in onnxruntime-web (WebGPU, WASM) and onnxruntime.
- Inputs: `input_ids` [Q] int64 (Q new tokens), and `past_key_<l>` / `past_value_<l>` [8, P, 128]
  float32 for each of the 28 layers (P cached positions; start with P = 0).
- Outputs, for the Q new positions: `logp` [Q, 151936] (log-probabilities); per layer, [28, Q]:
  `layer_delta`, `layer_delta_full`, `layer_rel` (size of each layer's residual update),
  `attn_reach`, `attn_reach_max`, `attn_far`, `attn_entropy`, `attn_sink`, `attn_peak`
  (where attention goes); [Q, 1024]: `pre`, `post`, `mid` (hidden states for drift); and
  `present_key_<l>` / `present_value_<l>`, the cache for the next step.
- Made with `sonify export-onnx` ([source]({REPO_URL})); checked against the PyTorch model
  (normalized controls within 0.004 on a 0-1 scale).

Derived from [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by the Qwen team, Apache 2.0
(LICENSE).
"""


def wrangler(*args: str, capture: bool = False) -> str:
    r = subprocess.run(["wrangler", *args], check=True, text=True, capture_output=capture)
    return r.stdout if capture else ""


def ensure_pages_project() -> None:
    out = wrangler("pages", "project", "list", capture=True)  # a table: │ llm-sonify │ llm-sonify-xyz.pages.dev │ ...
    if not re.search(rf"[│|]\s*{re.escape(PAGES_PROJECT)}\s*[│|]", out):
        wrangler("pages", "project", "create", PAGES_PROJECT, "--production-branch", "main")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sonify.deploy", description=__doc__.split("\n")[0])
    p.add_argument("--user", default=None, help="Hugging Face user or org (default: the logged-in user)")
    p.add_argument("--dry-run", action="store_true", help="build and show what would be uploaded")
    args = p.parse_args(argv)
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    user = args.user or api.whoami()["name"]
    cfg = config.load()
    man = web.build_model_dir(cfg, "q8")
    graph = (web.MODEL_DIR / man["model_file"]).resolve()
    sha = web.sha256(graph)
    model_id = f"{user}/{MODEL_REPO}"

    stage = Path(tempfile.mkdtemp(prefix="sonify-deploy-"))
    try:
        # 1. the graph
        remote = None
        if api.repo_exists(model_id):
            info = api.get_paths_info(model_id, [man["model_file"]], expand=True)
            remote = info[0] if info else None
        same = remote is not None and remote.lfs is not None and remote.lfs.sha256 == sha
        print(f"{model_id}: graph {sha[:16]}... " + ("already there" if same else "to upload"))
        card = stage / "model"
        card.mkdir()
        (card / "README.md").write_text(model_card())
        shutil.copyfile(hf_hub_download("Qwen/Qwen3-0.6B", "LICENSE"), card / "LICENSE")
        if args.dry_run:
            revision = "<commit>"
        else:
            api.create_repo(model_id, repo_type="model", exist_ok=True, private=False)
            api.upload_folder(repo_id=model_id, folder_path=card, commit_message="model card")
            if not same:
                api.upload_file(path_or_fileobj=str(graph), path_in_repo=man["model_file"], repo_id=model_id,
                                commit_message=f"graph {sha[:16]}")
            info = api.get_paths_info(model_id, [man["model_file"]], expand=True)[0]
            revision = info.last_commit.oid
        url = f"https://huggingface.co/{model_id}/resolve/{revision}/{man['model_file']}"

        # 2. the site, pinned to that commit
        site = stage / "site"
        web.build_site(cfg, site, url, repo_url=REPO_URL)
        files = sorted(str(f.relative_to(site)) for f in site.rglob("*") if f.is_file())
        print(f"site: {len(files)} files, graph at {url}")
        if args.dry_run:
            print("  " + "\n  ".join(files))
            return 0

        # 3. Cloudflare Pages
        ensure_pages_project()
        wrangler("pages", "deploy", str(site), "--project-name", PAGES_PROJECT, "--branch", "main",
                 "--commit-dirty=true", "--commit-message", f"llm-sonify site, graph {sha[:16]}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"\nmodel: https://huggingface.co/{model_id}\nsite:  {SITE_URL}  (also https://{PAGES_PROJECT}.pages.dev)")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    sys.exit(main())
