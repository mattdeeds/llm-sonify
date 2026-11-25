"""The browser version's model: Qwen3's forward step as one ONNX graph that
also computes the trace features. See docs/plan.md, "Browser version".

The graph takes Q new token ids on top of a KV cache of P positions and
returns, for each new position, what capture.Capturer records: the
log-probabilities, the per-layer residual updates, attention reach / far /
entropy / sink / peak, and the vectors that drift is measured on. Attention
is computed explicitly (no fused attention op), so its weights exist to be
summarized, and only the summaries leave the graph.

The same file runs in Python's onnxruntime (OnnxCapturer: calibration, the
examples, checks) and in the browser (onnxruntime-web).

    sonify export-onnx              -> onnx/<model>.fp32.onnx, .q4.onnx, .q8.onnx, .json
    sonify ... --onnx q8            capture with the q8 graph ([model].onnx_calibration picks the calibration)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .capture import Capturer, eos_ids
from .config import PROJECT_DIR, model_slug

ONNX_DIR = PROJECT_DIR / "onnx"
BLOCKS = {4: 32, 8: 128}  # bits -> weights per quantization block (8-bit at 128: same fidelity as 32, 10% smaller)
# Quantization layouts: weight name (StepModel's: layers.<i>.w{q,k,v,o,g,u,d}, lm_head) -> bits, None = fp32.
QUANTS = {
    "fp32": lambda w: None,
    "q4": lambda w: 4,
    "q8": lambda w: 8,
}

# Per-layer outputs, each [L, Q]. Their meaning is capture.Capturer._features'.
LAYER_OUTPUTS = ("layer_delta", "layer_delta_full", "layer_rel", "attn_reach", "attn_reach_max",
                 "attn_far", "attn_entropy", "attn_sink", "attn_peak")
VECTOR_OUTPUTS = ("pre", "post", "mid")  # [Q, D]: drift (pre/post vs the previous position), drift_ctx (mid)


def paths(model_id: str, quant: str, directory: Path = ONNX_DIR) -> tuple[Path, Path]:
    base = Path(directory) / model_slug(model_id)
    return Path(f"{base}.{quant}.onnx"), Path(f"{base}.json")


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _p(t: torch.Tensor) -> torch.nn.Parameter:
    return torch.nn.Parameter(t.detach().clone().contiguous(), requires_grad=False)


class _Layer(torch.nn.Module):
    """One decoder layer's weights. Linear weights are stored [in, out], so
    the graph has MatMul(x, W) with W an initializer: what the quantizer
    looks for."""

    def __init__(self, layer):
        super().__init__()
        a, m = layer.self_attn, layer.mlp
        for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj):
            assert lin.bias is None
        self.ln1, self.ln2 = _p(layer.input_layernorm.weight), _p(layer.post_attention_layernorm.weight)
        self.qn, self.kn = _p(a.q_norm.weight), _p(a.k_norm.weight)
        self.wq, self.wk, self.wv, self.wo = (_p(l.weight.t()) for l in (a.q_proj, a.k_proj, a.v_proj, a.o_proj))
        self.wg, self.wu, self.wd = (_p(l.weight.t()) for l in (m.gate_proj, m.up_proj, m.down_proj))


class StepModel(torch.nn.Module):
    """Qwen3 forward step + trace features, unbatched.

    forward(input_ids [Q] int64, past_key_0, past_value_0, ... each [Hkv, P, Dh])
      -> logp [Q, V], the LAYER_OUTPUTS [L, Q], the VECTOR_OUTPUTS [Q, D],
         present_key_0, present_value_0, ... [Hkv, P+Q, Dh]

    The new positions are P..P+Q-1. Massive dims, far_tokens and the drift
    layer are baked in (recorded in the export's JSON).
    """

    def __init__(self, hf, massive_dims: list[int], far_tokens: int, drift_layer: int):
        super().__init__()
        c = hf.config.get_text_config()
        assert c.model_type == "qwen3", c.model_type
        assert not getattr(c, "use_sliding_window", False)
        assert c.rope_parameters["rope_type"] == "default"
        self.L, self.H, self.Hkv = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads
        self.Dh, self.D, self.eps = c.head_dim, c.hidden_size, c.rms_norm_eps
        self.scaling = self.Dh ** -0.5
        base = hf.model
        self.embed = _p(base.embed_tokens.weight)
        self.layers = torch.nn.ModuleList(_Layer(l) for l in base.layers)
        self.norm = _p(base.norm.weight)
        self.lm_head = _p(hf.lm_head.weight.t())
        self.register_buffer("inv_freq", base.rotary_emb.inv_freq.detach().clone().float())
        assert base.rotary_emb.attention_scaling == 1.0
        keep = torch.ones(self.D)
        keep[list(massive_dims)] = 0.0
        self.register_buffer("keep", keep)
        self.far = float(far_tokens)
        self.li = int(drift_layer)

    def forward(self, input_ids: torch.Tensor, *past: torch.Tensor):
        H, Hkv, Dh, eps = self.H, self.Hkv, self.Dh, self.eps
        Q, P = input_ids.shape[0], past[0].shape[1]
        pos = torch.arange(Q) + P  # absolute positions of the queries
        S = P + Q
        keys = torch.arange(S)
        dist = (pos[:, None] - keys[None, :]).float()  # [Q, S] tokens back
        causal = dist >= 0
        valid = causal & (keys[None, :] >= 1)  # position 0 is the attention sink
        far = (dist >= self.far).float()
        n_keys = pos.float().clamp_min(1.0)
        ent_norm = torch.where(n_keys > 1, n_keys.log(), torch.ones_like(n_keys))
        freqs = pos[:, None].float() * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()  # [Q, Dh], broadcast over heads
        neg = torch.finfo(torch.float32).min

        h = torch.nn.functional.embedding(input_ids, self.embed)  # [Q, D]; a Gather, which the quantizer handles
        resid = [h]
        presents = []
        feats: dict[str, list[torch.Tensor]] = {k: [] for k in LAYER_OUTPUTS if k.startswith("attn")}
        for i, w in enumerate(self.layers):
            x = _rms(h, w.ln1, eps)
            q = _rms((x @ w.wq).reshape(Q, H, Dh), w.qn, eps).transpose(0, 1)  # [H, Q, Dh]
            k = _rms((x @ w.wk).reshape(Q, Hkv, Dh), w.kn, eps).transpose(0, 1)
            v = (x @ w.wv).reshape(Q, Hkv, Dh).transpose(0, 1)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            k = torch.cat((past[2 * i], k), dim=1)  # [Hkv, S, Dh]
            v = torch.cat((past[2 * i + 1], v), dim=1)
            presents += [k, v]
            kr = k[:, None].expand(Hkv, H // Hkv, S, Dh).reshape(H, S, Dh)
            vr = v[:, None].expand(Hkv, H // Hkv, S, Dh).reshape(H, S, Dh)
            s = torch.matmul(q, kr.transpose(1, 2)) * self.scaling  # [H, Q, S]
            att = torch.softmax(torch.where(causal, s, neg), dim=-1)
            o = torch.matmul(att, vr).transpose(0, 1).reshape(Q, H * Dh)
            h = h + o @ w.wo
            x = _rms(h, w.ln2, eps)
            h = h + (torch.nn.functional.silu(x @ w.wg) * (x @ w.wu)) @ w.wd
            resid.append(h)

            # Where this layer's attention went (capture.Capturer._features).
            feats["attn_sink"].append(att[..., 0].mean(0))
            wv = att * valid
            wv = wv / wv.sum(-1, keepdim=True).clamp_min(1e-12)
            reach = (wv * dist).sum(-1)  # [H, Q]
            feats["attn_reach"].append(reach.mean(0))
            feats["attn_reach_max"].append(reach.amax(0))
            feats["attn_far"].append((wv * far).sum(-1).mean(0))
            hmax = reach.argmax(0)  # [Q]
            wh = torch.gather(wv, 0, hmax[None, :, None].expand(1, Q, S))[0]  # [Q, S]
            feats["attn_peak"].append(wh.argmax(-1))
            ent = torch.where(wv > 0, -wv * torch.log(torch.where(wv > 0, wv, 1.0)), 0.0).sum(-1)
            feats["attn_entropy"].append((ent / ent_norm).mean(0))

        pre = h
        post = _rms(h, self.norm, eps)
        logp = torch.log_softmax(post @ self.lm_head, dim=-1)

        R = torch.stack(resid)  # [L+1, Q, D]
        delta = R[1:] - R[:-1]
        keep = self.keep
        out = {
            "layer_delta_full": delta.norm(dim=-1),
            "layer_delta": (delta * keep).norm(dim=-1),
            "layer_rel": (delta * keep).norm(dim=-1) / (R[:-1] * keep).norm(dim=-1).clamp_min(1e-6),
        }
        out.update({k: torch.stack(v) for k, v in feats.items()})
        mid = R[self.li] * keep
        mid = mid / mid.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        vec = {"pre": pre * keep, "post": post * keep, "mid": mid}
        return (logp, *(out[k] for k in LAYER_OUTPUTS), *(vec[k] for k in VECTOR_OUTPUTS), *presents)


def io_names(n_layers: int) -> tuple[list[str], list[str]]:
    ins = ["input_ids"] + [f"past_{kv}_{i}" for i in range(n_layers) for kv in ("key", "value")]
    outs = (["logp", *LAYER_OUTPUTS, *VECTOR_OUTPUTS]
            + [f"present_{kv}_{i}" for i in range(n_layers) for kv in ("key", "value")])
    return ins, outs


def step_features(outs: dict[str, torch.Tensor], cap: Capturer) -> dict[str, torch.Tensor]:
    """Graph outputs (as tensors) -> the feature dict Capturer._record reads."""
    f = cap._logit_features(outs["logp"])
    for k in LAYER_OUTPUTS:
        f[k] = outs[k]
    for k in VECTOR_OUTPUTS:
        f[k] = outs[k]
    return f


# ------------------------------------------------------------------ export
def export(cfg: dict, quants: list[str], directory: Path = ONNX_DIR, log=print) -> dict:
    """Check StepModel against the PyTorch capture, export fp32, check the
    export, then quantize. Returns the JSON written next to the files."""
    cap = Capturer(cfg)
    cc = cfg["capture"]
    L = cap.n_layers
    li = int(round(float(cc["drift_depth"]) * L))
    m = StepModel(cap.model, cap.massive_dims, int(cc["far_tokens"]), li).eval()
    log(f"massive dims {cap.massive_dims}, far_tokens {cc['far_tokens']}, drift layer {li}")

    err = check_step_model(cap, m)
    log(f"StepModel vs PyTorch capture: max relative error {err:.2e}")

    fp32, meta_path = paths(cfg["model"]["id"], "fp32", directory)
    fp32.parent.mkdir(parents=True, exist_ok=True)
    c = cap.model.config.get_text_config()
    meta = {
        "model": cfg["model"]["id"],
        "n_layers": L, "n_heads": c.num_attention_heads, "n_kv_heads": c.num_key_value_heads,
        "head_dim": c.head_dim, "hidden_size": c.hidden_size, "vocab_size": c.vocab_size,
        "massive_dims": cap.massive_dims, "far_tokens": int(cc["far_tokens"]),
        "drift_depth": float(cc["drift_depth"]), "drift_layer": li,
        "inputs": io_names(L)[0], "outputs": io_names(L)[1],
        "quant": {},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "versions": {"torch": str(torch.__version__)},
    }
    t0 = time.time()
    _export_fp32(m, fp32, L)
    log(f"exported {fp32} in {time.time() - t0:.0f} s")
    import onnx
    import onnxruntime
    meta["versions"].update(onnx=onnx.__version__, onnxruntime=onnxruntime.__version__)
    meta["quant"]["fp32"] = {"file": fp32.name, "bytes": _size(fp32)}

    for q in quants:
        if q == "fp32":
            continue
        t0 = time.time()
        path = quantize(fp32, q, directory)
        meta["quant"][q] = {"file": path.name, "bytes": _size(path), "blocks": BLOCKS,
                            "bits": {w: QUANTS[q](w) for w in ("layers.0.wq", "layers.0.wd", "lm_head")}}
        log(f"quantized {path} ({_size(path) / 1e6:.0f} MB) in {time.time() - t0:.0f} s")
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def _size(path: Path) -> int:
    data = Path(f"{path}.data")
    return path.stat().st_size + (data.stat().st_size if data.exists() else 0)


def _example_inputs(m: StepModel, Q: int, P: int) -> tuple[torch.Tensor, ...]:
    past = [torch.randn(m.Hkv, P, m.Dh) for _ in range(2 * m.L)]
    return (torch.randint(0, 1000, (Q,)), *past)


def _export_fp32(m: StepModel, path: Path, L: int) -> None:
    ins, outs = io_names(L)
    Qd = torch.export.Dim("Q", min=1, max=8192)
    Pd = torch.export.Dim("P", min=0, max=8192)
    shapes = ({0: Qd}, tuple({1: Pd} for _ in range(2 * L)))  # forward(input_ids, *past)
    with torch.no_grad():
        prog = torch.onnx.export(m, _example_inputs(m, 5, 3), dynamo=True, input_names=ins, output_names=outs,
                                 dynamic_shapes=shapes, optimize=True, verbose=False)
    for f in (path, Path(f"{path}.data")):
        f.unlink(missing_ok=True)
    prog.save(str(path), external_data=True)


def quantize(fp32: Path, quant: str, directory: Path = ONNX_DIR) -> Path:
    """Block-wise weight-only quantization (blocks of BLOCKS[bits] along the
    input dim, asymmetric, round to nearest): each MatMul with a constant
    weight becomes MatMulNBits at the bits QUANTS[quant] gives that weight.
    Activations stay fp32 (accuracy_level unset). The embedding is tied to
    lm_head: with an 8-bit lm_head it reads lm_head's weights; otherwise
    it gets its own 4-bit GatherBlockQuantized table."""
    import onnx

    rule = QUANTS[quant]
    out = fp32.with_name(fp32.name.replace(".fp32.", f".{quant}."))
    model = onnx.load(str(fp32), load_external_data=True)
    inits = {t.name for t in model.graph.initializer}
    weights = {n.name: n.input[1] for n in model.graph.node if n.op_type == "MatMul" and n.input[1] in inits}
    for bits in (8, 4):
        nodes = [n for n, w in weights.items() if rule(w) == bits]
        if nodes:
            model = _nbits(model, bits, nodes, ("MatMul",))
    if rule("lm_head") == 8:
        _share_embedding(model)
    else:
        gather = [n.name for n in model.graph.node if n.op_type == "Gather" and n.input[0] == "embed"]
        model = _nbits(model, 4, gather, ("Gather",))
    for f in (out, Path(f"{out}.data")):
        f.unlink(missing_ok=True)
    big = model.ByteSize() > 2_000_000_000
    onnx.save(model, str(out), save_as_external_data=big, location=out.name + ".data")
    return out


def _nbits(model, bits: int, nodes: list[str], ops: tuple[str, ...]):
    from onnxruntime.quantization.matmul_nbits_quantizer import (DefaultWeightOnlyQuantConfig,
                                                                   MatMulNBitsQuantizer)
    axes = (("MatMul", 0), ("Gather", 1))
    qc = DefaultWeightOnlyQuantConfig(block_size=BLOCKS[bits], is_symmetric=False, bits=bits,
                                      op_types_to_quantize=ops, quant_axes=axes)
    # nodes_to_include adds to the op-type match rather than restricting it: exclude the rest instead.
    keep = set(nodes)
    exclude = [n.name for n in model.graph.node if n.name not in keep]
    qz = MatMulNBitsQuantizer(model, bits=bits, block_size=BLOCKS[bits], is_symmetric=False, nodes_to_exclude=exclude,
                              op_types_to_quantize=ops, quant_axes=axes, algo_config=qc)
    qz.process()
    return qz.model.model


def _share_embedding(model) -> None:
    """Replace the embedding Gather with rows read from lm_head's 8-bit
    MatMulNBits weights ([V, D / block, block] uint8, per-block scale and
    zero point): the same values, since the embedding is tied to lm_head,
    and no second table."""
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    gi = next(i for i, n in enumerate(g.node) if n.op_type == "Gather" and n.input[0] == "embed")
    gather = g.node[gi]
    mm = next(n for n in g.node if n.op_type == "MatMulNBits" and n.input[1].startswith("lm_head"))
    attrs = {a.name: helper.get_attribute_value(a) for a in mm.attribute}
    assert attrs["bits"] == 8 and len(mm.input) >= 4, (attrs, list(mm.input))
    qw, sc, zp = mm.input[1], mm.input[2], mm.input[3]
    ids, out = gather.input[1], gather.output[0]
    g.initializer.extend([numpy_helper.from_array(np.array([-1], np.int64), "embed_axes"),
                          numpy_helper.from_array(np.array([-1, attrs["K"]], np.int64), "embed_shape")])
    nodes = [
        helper.make_node("Gather", [qw, ids], ["embed_q"], axis=0, name="embed_gather_q"),
        helper.make_node("Cast", ["embed_q"], ["embed_qf"], to=TensorProto.FLOAT, name="embed_cast_q"),
        helper.make_node("Gather", [zp, ids], ["embed_zp"], axis=0, name="embed_gather_zp"),
        helper.make_node("Cast", ["embed_zp"], ["embed_zpf"], to=TensorProto.FLOAT, name="embed_cast_zp"),
        helper.make_node("Unsqueeze", ["embed_zpf", "embed_axes"], ["embed_zp3"], name="embed_unsq_zp"),
        helper.make_node("Gather", [sc, ids], ["embed_sc"], axis=0, name="embed_gather_sc"),
        helper.make_node("Unsqueeze", ["embed_sc", "embed_axes"], ["embed_sc3"], name="embed_unsq_sc"),
        helper.make_node("Sub", ["embed_qf", "embed_zp3"], ["embed_c"], name="embed_sub"),
        helper.make_node("Mul", ["embed_c", "embed_sc3"], ["embed_w"], name="embed_mul"),
        helper.make_node("Reshape", ["embed_w", "embed_shape"], [out], name="embed_reshape"),
    ]
    del g.node[gi]
    for k, n in enumerate(nodes):
        g.node.insert(gi + k, n)
    emb = next(i for i, t in enumerate(g.initializer) if t.name == "embed")
    del g.initializer[emb]


@torch.no_grad()
def check_step_model(cap: Capturer, m: StepModel, prompt: str = "The capital of France is Paris. It is",
                     n_steps: int = 4) -> float:
    """Prefill + a few cached steps through both; worst relative error over
    the features capture records (attn_peak must match exactly)."""
    ids = cap.encode(prompt)[0]
    n = ids.shape[0]
    past = [torch.zeros(m.Hkv, 0, m.Dh) for _ in range(2 * m.L)]
    ins, outs = io_names(m.L)
    worst = 0.0
    cap._past = None
    seq, q_abs = ids, torch.arange(n)
    for step in range(n_steps + 1):
        ref = cap._step(seq, q_abs)
        got = dict(zip(outs, m(seq, *past)))
        past = [got[k] for k in outs if k.startswith("present_")]
        worst = max(worst, _compare(ref, step_features(got, cap))[0])
        nxt = int(ref["logp"][-1].argmax())
        seq, q_abs = torch.tensor([nxt]), torch.tensor([int(q_abs[-1]) + 1])
    return worst


def _compare(ref: dict, got: dict, strict: bool = True) -> tuple[float, float]:
    """(worst relative error over the float features, share of attn_peak
    that differ). strict: attn_peak must match exactly."""
    worst, peak = 0.0, 0.0
    for k in ("logp", "entropy", *LAYER_OUTPUTS, *VECTOR_OUTPUTS):
        a, b = ref[k].float(), got[k].float()
        if k == "attn_peak":
            peak = float((ref[k] != got[k]).float().mean())
            if strict and peak:
                raise AssertionError(f"attn_peak differs at {torch.nonzero(ref[k] != got[k])[:5].tolist()}")
            continue
        if k == "logp":  # the far tail of the distribution is noise; compare where it matters
            keep = ref[k] > -30
            a, b = a[keep], b[keep]
        scale = a.abs().max().clamp_min(1e-6)
        worst = max(worst, float((a - b).abs().max() / scale))
    return worst, peak


# ------------------------------------------------------------------ runner
class OnnxCapturer(Capturer):
    """Capturer whose forward step is the exported graph, run by onnxruntime
    on the CPU. Traces carry header["variant"] = "onnx-<quant>" and are
    normalized against that variant's calibration."""

    def __init__(self, cfg: dict, directory: Path = ONNX_DIR, path: Path | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer, GenerationConfig

        self.cfg = cfg
        mc, cc = cfg["model"], cfg["capture"]
        quant = mc["onnx"]
        if path is None and quant not in QUANTS:
            raise ValueError(f"[model].onnx must be one of {list(QUANTS)}, not {quant!r}")
        default, meta_path = paths(mc["id"], quant if path is None else "fp32", directory)
        path = Path(path or default)
        if not path.exists():
            raise FileNotFoundError(f"no ONNX export at {path}; run `sonify export-onnx`")
        self.meta = json.loads(meta_path.read_text())
        for key in ("far_tokens", "drift_depth"):
            if float(cc[key]) != float(self.meta[key]):
                raise ValueError(f"[capture].{key} = {cc[key]} but the ONNX graph was exported with "
                                 f"{self.meta[key]}; re-run `sonify export-onnx`")
        if not cc["attention"]:
            raise ValueError("the ONNX graph always computes attention features; set [capture].attention = true")
        md = cc.get("massive_dims", "auto")
        if md != "auto" and sorted(int(d) for d in md) != self.meta["massive_dims"]:
            raise ValueError(f"[capture].massive_dims {md} differ from the export's {self.meta['massive_dims']}")

        self.variant = f"onnx-{quant}"
        self.device = "cpu"
        self.attention = True
        self.tok = AutoTokenizer.from_pretrained(mc["id"])
        self.eos_ids = eos_ids(self.tok, GenerationConfig.from_pretrained(mc["id"]))
        self.n_layers, self.n_heads = self.meta["n_layers"], self.meta["n_heads"]
        self.vocab_size = self.meta["vocab_size"]
        self.massive_dims = self.meta["massive_dims"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self._in, self._out = io_names(self.n_layers)
        self._past = None

    @staticmethod
    def runtime_versions() -> dict:
        import onnxruntime
        return {"onnxruntime": onnxruntime.__version__}

    def _step(self, ids: torch.Tensor, q_abs: torch.Tensor) -> dict[str, torch.Tensor]:
        if self._past is None:
            m = self.meta
            empty = np.zeros((m["n_kv_heads"], 0, m["head_dim"]), np.float32)
            self._past = [empty] * (2 * self.n_layers)
        assert int(q_abs[0]) == self._past[0].shape[1], "positions must follow the cache"
        feed = {"input_ids": ids.numpy().astype(np.int64)}
        feed.update(zip(self._in[1:], self._past))
        res = dict(zip(self._out, self.sess.run(None, feed)))
        self._past = [res[k] for k in self._out if k.startswith("present_")]
        return step_features({k: torch.from_numpy(v) for k, v in res.items() if not k.startswith("present_")}, self)


def check_export(cfg: dict, quant: str = "fp32", prompt: str = "The capital of France is Paris. It is",
                 n_steps: int = 4) -> tuple[float, float]:
    """The exported graph (onnxruntime) against the PyTorch capture: (worst
    relative error, share of attn_peak that differ). fp32 must match;
    quantized graphs just report (sonify/onnx_compare.py looks closer)."""
    cap = Capturer(cfg)
    oc = OnnxCapturer({**cfg, "model": {**cfg["model"], "onnx": quant}})
    ids = cap.encode(prompt)[0]
    n = ids.shape[0]
    cap._past = oc._past = None
    seq, q_abs, worst, peaks = ids, torch.arange(n), 0.0, []
    for _ in range(n_steps + 1):
        ref, got = cap._step(seq, q_abs), oc._step(seq, q_abs)
        err, peak = _compare(ref, got, strict=quant == "fp32")
        worst = max(worst, err)
        peaks.append(peak)
        seq, q_abs = torch.tensor([int(ref["logp"][-1].argmax())]), torch.tensor([int(q_abs[-1]) + 1])
    return worst, float(np.mean(peaks))
