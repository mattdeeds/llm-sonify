# llm-sonify plan

Bio-sonification, but the biosignal is a local LLM's internals while it writes.
The aim is a sound you can learn to read by ear: confident vs unsure, recall
from far back, topic switches, loops.

## Decisions (2026-11-20)

| | Choice | Why |
|---|---|---|
| Model | `Qwen/Qwen3-0.6B`, plain continuation, greedy | Already in the HF cache. All 28 layers are softmax attention, so attention reach works in every layer. Qwen3.5-0.8B is newer but 18 of its 24 layers are linear attention (Gated DeltaNet) with no attention weights. |
| Device | CPU, fp32 | 25.8 tok/s with hidden states + attention weights vs 20.8 on MPS |
| Live audio | sounddevice, plus OSC out of the control signals | Same numpy synth live and offline. OSC lets VCV Rack or SuperCollider play along. SuperCollider isn't installed. |
| Location | `nursery/audio/experiments/llm-sonify`, no repo of its own | The two-tier rule for young projects |

## Pipeline

capture.py -> trace JSONL -> features.py (+ calibration JSON) -> control signals in [0, 1] -> synth.py (offline WAV) or live.py (sounddevice + OSC) ; plot.py for checking.

A trace record describes the forward pass that *chose* a token: the
distribution it came from, per-layer residual updates at that query position,
where its attention went, and the drift of the final residual from the
previous position. Prompt tokens get teacher-forced records (phase "prompt").

## Gotchas found

- `hidden_states[-1]` is the residual *after* the final norm (checked for
  Qwen3; GPT-2's ln_f is the same). The capture hooks the final norm to get the
  last layer's real output, so the last layer's update and the pre-norm drift
  are right. `drift` uses the post-norm vector (what the LM head reads),
  `drift_pre` the raw residual.
- Qwen adds no BOS token, but position 0 is still the attention sink: median
  sink share is 0.5-0.86 in layers 3-27. Reach and attention entropy leave it
  out; its share is recorded as `attn_sink`.
- Raw attention reach (mean tokens back) grows with context length, about
  linearly: 1 -> 9 tokens over the first 27. Features must remove that trend
  (reach relative to position, or mass beyond `far_tokens`) or every long
  generation just gets wetter.
- Per-layer update norms span 5 (early) to 218 (last layer) at the median, so
  per-layer normalization is essential.
- Incremental (KV cache) features match a full teacher-forced forward to 5e-5.

## Phases

1. Environment + plan. Done 2026-11-20.
2. Capture + per-token table + sanity checks. Done 2026-11-21.
3. Calibration and normalization.
4. Offline render of the contrast prompts, plots, listening notes.
5. Live mode (sounddevice + OSC).
6. Stretch, only when asked: SAE feature motifs; weights as wavetables.
