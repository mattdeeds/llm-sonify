"""Run a causal LM token by token and record its internals as a JSONL trace.

One record per token. A record describes the forward pass that *chose* the
token: the next-token distribution it was drawn from, the per-layer updates to
the residual stream at the query position, where that position's attention
went, and how far the final residual moved from the previous position.

Prompt tokens get records too (phase "prompt"): the model's prediction of each
prompt token from the one before it, teacher-forced. Position 0 has no record;
it is the attention sink and its prediction is unconditioned.

Trace layout: a "header" line, the "token" lines, then an "end" line.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import torch

FINAL_NORM_NAMES = ("norm", "ln_f", "final_layer_norm", "final_norm")


def _round(x, nd: int = 5):
    if isinstance(x, float):
        if x == 0.0 or not math.isfinite(x):
            return x
        return round(x, max(0, nd - 1 - int(math.floor(math.log10(abs(x))))))
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def eos_ids(tok, generation_config) -> set[int]:
    eos = generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if tok.eos_token_id is not None:
        eos.append(tok.eos_token_id)
    return set(eos)


def make_capturer(cfg: dict) -> "Capturer":
    """PyTorch, or the browser version's ONNX graph when [model].onnx is set."""
    if cfg["model"].get("onnx"):
        from .onnx_model import OnnxCapturer
        return OnnxCapturer(cfg)
    return Capturer(cfg)


def _find_final_norm(model) -> torch.nn.Module:
    base = model.base_model
    for name in FINAL_NORM_NAMES:
        mod = getattr(base, name, None)
        if isinstance(mod, torch.nn.Module):
            return mod
    raise RuntimeError(f"can't find the final norm of {type(base).__name__}; add its name to FINAL_NORM_NAMES")


class Capturer:
    """Loads the model once; `run` captures one prompt."""

    def __init__(self, cfg: dict):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        mc, cc = cfg["model"], cfg["capture"]
        self.device = mc["device"]
        self.attention = bool(cc["attention"])
        self.tok = AutoTokenizer.from_pretrained(mc["id"])
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                mc["id"],
                dtype=getattr(torch, mc["dtype"]),
                # SDPA/flash don't return attention weights; eager does.
                attn_implementation="eager" if self.attention else "sdpa",
            )
            .to(self.device)
            .eval()
        )
        tc = self.model.config.get_text_config()
        self.n_layers = tc.num_hidden_layers
        self.n_heads = tc.num_attention_heads
        self.vocab_size = self.model.config.get_text_config().vocab_size

        # hidden_states[-1] is the *post*-final-norm residual in most HF models,
        # so the last layer's update can't be read off hidden_states. Grab the
        # final norm's input (last layer output) and output instead.
        self._norm_io: tuple[torch.Tensor, torch.Tensor] | None = None
        self.final_norm = _find_final_norm(self.model)
        self.final_norm.register_forward_hook(self._grab_norm)

        self.eos_ids = eos_ids(self.tok, self.model.generation_config)
        self.variant = None  # e.g. "onnx-q4": another runtime, with its own calibration

        md = cc.get("massive_dims", "auto")
        self.massive_dims = self._find_massive_dims(float(cc["massive_share"])) if md == "auto" else [int(d) for d in md]
        d_model = tc.hidden_size
        self._keep = torch.ones(d_model, device=self.device)
        self._keep[self.massive_dims] = 0.0

    def _grab_norm(self, module, inputs, output):
        self._norm_io = (inputs[0].detach(), output.detach())

    PROBE_TEXTS = (
        "The old lighthouse keeper climbed the stairs every evening. She lit the lamp, wrote in her log, and watched the ships.",
        "import numpy as np\n\ndef moving_average(x, n):\n    return np.convolve(x, np.ones(n) / n, mode='valid')\n",
        "Q: What is 17 times 23?\nA: 17 times 23 is 391.\nQ: What is the boiling point of water at sea level?\nA:",
        "Le petit chat dort sur le canapé. Il fait beau aujourd'hui, et les enfants jouent dans le jardin.",
    )

    @torch.no_grad()
    def _find_massive_dims(self, share_x_uniform: float) -> list[int]:
        """Dims whose mean share of a layer's update energy, in their worst
        layer, exceeds share_x_uniform / d_model. Position 0 is skipped."""
        shares = []
        for text in self.PROBE_TEXTS:
            ids = self.tok(text, return_tensors="pt").input_ids.to(self.device)
            out = self.model(ids, output_hidden_states=True)
            resid = torch.stack([h[0] for h in out.hidden_states[:-1]] + [self._norm_io[0][0]]).float()[:, 1:]
            sq = (resid[1:] - resid[:-1]) ** 2  # [L, T, D]
            shares.append((sq / sq.sum(-1, keepdim=True)).mean(1))
        worst = torch.stack(shares).mean(0).amax(0)  # [D]
        thresh = share_x_uniform / worst.numel()
        return sorted(int(d) for d in torch.nonzero(worst > thresh).flatten())

    # ---------------------------------------------------------------- prompt
    def encode(self, prompt: str) -> torch.Tensor:
        fmt = self.cfg["model"]["prompt_format"]
        if fmt == "raw":
            return self.tok(prompt, return_tensors="pt").input_ids
        if fmt == "chat":
            enc = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            )
            return enc["input_ids"] if hasattr(enc, "keys") else enc
        raise ValueError(f"prompt_format must be raw or chat, not {fmt!r}")

    # -------------------------------------------------------------- features
    @torch.no_grad()
    def _features(self, out, q_abs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-query-position features from one forward pass.

        q_abs: absolute positions of the queries in this pass, shape [Q].
        Per-layer arrays come back as [L, Q], everything else [Q, ...].
        """
        cc = self.cfg["capture"]
        f = self._logit_features(torch.log_softmax(out.logits[0].float(), dim=-1))

        pre, post = self._norm_io
        hs = out.hidden_states  # L+1 entries, the last one usually post-norm
        assert len(hs) == self.n_layers + 1, (len(hs), self.n_layers)
        resid = torch.stack([h[0] for h in hs[:-1]] + [pre[0]]).float()  # [L+1, Q, D]
        delta = resid[1:] - resid[:-1]
        keep = self._keep
        f["layer_delta_full"] = delta.norm(dim=-1)  # [L, Q]
        f["layer_delta"] = (delta * keep).norm(dim=-1)  # massive dims left out
        f["layer_rel"] = f["layer_delta"] / (resid[:-1] * keep).norm(dim=-1).clamp_min(1e-6)
        f["pre"] = pre[0].float() * keep  # [Q, D], for drift
        f["post"] = post[0].float() * keep
        li = int(round(float(cc["drift_depth"]) * self.n_layers))
        f["mid"] = torch.nn.functional.normalize(hs[li][0].float() * keep, dim=-1)  # for drift_ctx

        if self.attention:
            att = torch.stack([a[0] for a in out.attentions]).float()  # [L, H, Q, S]
            S = att.shape[-1]
            keys = torch.arange(S, device=att.device)
            q = q_abs.to(att.device)
            dist = (q[:, None] - keys[None, :]).float()  # [Q, S] tokens back
            # Position 0 is the attention sink: it soaks up attention whenever a
            # head has nowhere useful to look. Leave it out of reach/entropy and
            # report its share separately.
            valid = (keys[None, :] >= 1) & (dist >= 0)
            f["attn_sink"] = att[..., 0].mean(1)
            w = att * valid
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
            reach = (w * dist).sum(-1)  # [L, H, Q]
            f["attn_reach"] = reach.mean(1)
            f["attn_reach_max"] = reach.amax(1)
            f["attn_far"] = (w * (dist >= float(cc["far_tokens"]))).sum(-1).mean(1)
            # Where it looked: per layer, the key position the furthest-looking
            # head weights most (the ambient style replays the note from there).
            hmax = reach.argmax(1)  # [L, Q]
            wh = torch.gather(w, 1, hmax[:, None, :, None].expand(-1, 1, -1, S))[:, 0]  # [L, Q, S]
            f["attn_peak"] = wh.argmax(-1)  # [L, Q], absolute positions
            n_keys = q.float().clamp_min(1.0)  # keys 1..q
            ent = torch.special.entr(w).sum(-1)  # nats, [L, H, Q]
            norm = torch.where(n_keys > 1, n_keys.log(), torch.ones_like(n_keys))
            f["attn_entropy"] = (ent / norm).mean(1)
        return f

    def _logit_features(self, logp: torch.Tensor) -> dict[str, torch.Tensor]:
        """logp [Q, V] -> the next-token distribution's features."""
        p = logp.exp()
        f: dict[str, torch.Tensor] = {"logp": logp}
        f["entropy"] = -(p * logp).sum(-1)
        f["top_p"], f["top_i"] = p.topk(int(self.cfg["capture"]["top_k"]), dim=-1)
        return f

    @torch.no_grad()
    def _step(self, ids: torch.Tensor, q_abs: torch.Tensor) -> dict[str, torch.Tensor]:
        """One forward pass over the token ids `ids` [Q] (absolute positions
        q_abs) on top of the KV cache; returns their features. _past = None
        starts a new sequence."""
        kw = dict(output_hidden_states=True, output_attentions=self.attention, use_cache=True)
        out = self.model(ids[None].to(self.device), past_key_values=self._past, **kw)
        self._past = out.past_key_values
        return self._features(out, q_abs)

    # --------------------------------------------------------------- records
    def _ctx_step(self, mid: torch.Tensor) -> float:
        """Cosine distance from a running average of earlier positions'
        mid-layer residuals (a topic/language change detector), then fold
        this position into the average."""
        if self._ema is None:
            self._ema = mid.clone()
            return 0.0
        d = float(1 - torch.nn.functional.cosine_similarity(mid, self._ema, dim=0))
        a = float(self.cfg["capture"]["drift_ema"])
        self._ema = a * self._ema + (1 - a) * mid
        return d

    def _record(self, f, qi: int, pos: int, token_id: int, phase: str,
                prev: tuple[torch.Tensor, torch.Tensor] | None, t: float, drift_ctx: float = 0.0) -> dict:
        logp = f["logp"][qi]
        lp = float(logp[token_id])
        rec = {
            "type": "token",
            "pos": pos,
            "phase": phase,
            "id": int(token_id),
            "text": self.tok.decode([int(token_id)]),
            "t": round(t, 4),
            "entropy": float(f["entropy"][qi]),
            "surprisal": -lp,
            "p": math.exp(lp),
            "rank": int((logp > lp).sum()),
            "topk": {
                "ids": f["top_i"][qi].tolist(),
                "text": [self.tok.decode([int(i)]) for i in f["top_i"][qi]],
                "p": f["top_p"][qi].tolist(),
            },
            "layer_delta": f["layer_delta"][:, qi].tolist(),
            "layer_delta_full": f["layer_delta_full"][:, qi].tolist(),
            "layer_rel": f["layer_rel"][:, qi].tolist(),
        }
        for k in ("attn_reach", "attn_reach_max", "attn_far", "attn_entropy", "attn_sink", "attn_peak"):
            if k in f:
                rec[k] = f[k][:, qi].tolist()
        if prev is None:
            rec["drift"] = rec["drift_pre"] = 0.0
        else:
            cos = torch.nn.functional.cosine_similarity
            rec["drift"] = float(1 - cos(f["post"][qi], prev[1], dim=0))
            rec["drift_pre"] = float(1 - cos(f["pre"][qi], prev[0], dim=0))
        rec["drift_ctx"] = drift_ctx
        return {k: _round(v) if k not in ("t", "id", "pos", "rank") else v for k, v in rec.items()}

    def _choose(self, logp: torch.Tensor, gen: torch.Generator) -> int:
        cc = self.cfg["capture"]
        if cc["decoding"] == "greedy":
            return int(logp.argmax())
        if cc["decoding"] != "sample":
            raise ValueError(f"decoding must be greedy or sample, not {cc['decoding']!r}")
        probs = torch.softmax(logp / float(cc["temperature"]), dim=-1).cpu()
        sp, si = probs.sort(descending=True)
        keep = sp.cumsum(0) - sp < float(cc["top_p"])
        sp = sp * keep
        return int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)])

    # ------------------------------------------------------------------- run
    @torch.no_grad()
    def run(self, prompt: str, max_new_tokens: int | None = None,
            on_record: Callable[[dict], None] | None = None,
            include_prompt: bool = True,
            on_header: Callable[[dict], None] | None = None,
            force: list[int] | None = None) -> dict:
        """Capture one prompt. Returns {"header", "records", "end"}.

        Live mode: on_header gets the header before the prefill, on_record
        each record as soon as it exists. force: generate these token ids
        instead of choosing (teacher-forced replay of another trace).
        """
        import transformers

        cc = self.cfg["capture"]
        max_new = int(cc["max_new_tokens"] if max_new_tokens is None else max_new_tokens)
        if force is not None:
            max_new = len(force)
        ids = self.encode(prompt)
        n = ids.shape[1]
        gen = torch.Generator().manual_seed(int(cc["seed"]))
        header = {
            "type": "header",
            "model": self.cfg["model"]["id"],
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "vocab_size": self.vocab_size,
            "prompt": prompt,
            "prompt_format": self.cfg["model"]["prompt_format"],
            "prompt_ids": ids[0].tolist(),
            "massive_dims": self.massive_dims,
            "capture": dict(cc),
            "device": self.device,
            "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if self.variant:
            header["variant"] = self.variant
            header["versions"].update(self.runtime_versions())
        records: list[dict] = []
        if on_header:
            on_header(dict(header))

        def emit(rec):
            rec["i"] = len(records)
            records.append(rec)
            if on_record:
                on_record(rec)

        t0 = time.perf_counter()
        self._past = None
        f = self._step(ids[0], torch.arange(n))
        header["prefill_s"] = round(time.perf_counter() - t0, 4)
        # The context average runs over every position from 1 (0 is the sink),
        # whether or not prompt records are kept.
        self._ema = None
        ctx = [0.0] + [self._ctx_step(f["mid"][pos]) for pos in range(1, n)]
        if include_prompt:
            for pos in range(1, n - 1):
                prev = (f["pre"][pos - 1], f["post"][pos - 1])
                emit(self._record(f, pos, pos, int(ids[0, pos + 1]), "prompt", prev,
                                  time.perf_counter() - t0, ctx[pos]))

        qi, pos = n - 1, n - 1
        prev = (f["pre"][n - 2], f["post"][n - 2]) if n >= 2 else None
        stop = "max_new_tokens"
        dctx = ctx[n - 1]
        for step in range(max_new):
            tid = self._choose(f["logp"][qi], gen) if force is None else int(force[step])
            emit(self._record(f, qi, pos, tid, "gen", prev, time.perf_counter() - t0, dctx))
            if cc["stop_at_eos"] and tid in self.eos_ids:
                stop = "eos"
                break
            if step == max_new - 1:
                break
            prev = (f["pre"][qi], f["post"][qi])
            qi, pos = 0, pos + 1
            f = self._step(torch.tensor([tid]), torch.tensor([pos]))
            dctx = self._ctx_step(f["mid"][0])
        n_gen = sum(r["phase"] == "gen" for r in records)
        dt = time.perf_counter() - t0
        end = {"type": "end", "stop_reason": stop, "n_gen": n_gen, "total_s": round(dt, 3),
               "text": self.tok.decode([r["id"] for r in records if r["phase"] == "gen"])}
        return {"header": header, "records": records, "end": end}


def save_trace(trace: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(json.dumps(trace["header"], ensure_ascii=False) + "\n")
        for r in trace["records"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.write(json.dumps(trace["end"], ensure_ascii=False) + "\n")
    return path


def load_trace(path: str | Path) -> dict:
    header, records, end = None, [], None
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d["type"] == "header":
                header = d
            elif d["type"] == "token":
                records.append(d)
            elif d["type"] == "end":
                end = d
    return {"header": header, "records": records, "end": end}
