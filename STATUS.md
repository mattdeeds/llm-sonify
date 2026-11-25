---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-11-25
---

Sonify Qwen3-0.6B's internals while it generates: entropy, surprisal, top-k,
per-layer-band activity, attention reach, drift. All five phases work, and by
ear the mappings read clearly in live mode. `sonify live` plays prompts as
they are generated (sounddevice + OSC out), `sonify "prompt" --out x.wav`
renders offline, and `sonify examples` renders the six contrast prompts to
examples/ (WAVs regenerate, not committed). The README has the mapping, a
listening guide and the OSC addresses; docs/infographic.html is a one-page
visual explainer. A second, musical style (`--style ambient`, ambient.toml)
is done in all four phases: a voice-led melody in D dorian, harmony that
moves with drift and comes home at full stops, a halo of the candidates,
rests and light function words, quotes of recalled tokens, and live mode
with OSC for melody, harmony and quotes. The readout stays the default and
bit-identical. Next is a browser version (live mode on a web page, the model
in the visitor's browser), in four phases. Phases 1-3 are done: our own
ONNX export of the model step with the trace features computed inside,
8-bit (622 MB, sounds like PyTorch, the user agrees); a Web Worker that
runs it with onnxruntime-web (Chrome: 20 tokens/s on WebGPU, 5 on WASM,
matching Python token for token); and both sound engines in JavaScript in
an AudioWorklet, sample for sample the same as Python's renders
(`sonify web`, web/bench.html plays the last run).

## Next
- [ ] Listen: web/bench.html, Play after a run (ambient and readout) #hands
- [ ] Browser phase 4: the site (live mode in the page, download progress, example prompts), then deploy
- [ ] Stretch goals (SAE feature motifs; weights as wavetables) only if asked

## Milestones
- [x] 2026-11-21 Per-token capture with sanity checks
- [x] 2026-11-21 Calibration and normalized control signals
- [x] 2026-11-21 Contrast renders in examples/
- [x] 2026-11-23 Live mode on the Mac
- [x] 2026-11-23 Mappings checked by ear in live mode
- [x] 2026-11-24 Ambient style, live and offline
- [x] 2026-11-25 Browser version phase 1: 8-bit ONNX graph matches PyTorch
- [x] 2026-11-25 Browser version phase 2: the model runs in Chrome (WebGPU, WASM)
- [x] 2026-11-25 Browser version phase 3: the sound in JavaScript, same samples as Python
- [ ] Browser version: live mode on a web page
