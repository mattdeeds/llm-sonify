---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-12-02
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
bit-identical. The browser version (live mode on a web page, the model in
the visitor's browser) is built in four phases: our own ONNX export of the
model step with the trace features inside, 8-bit (622 MB); a Web Worker
that runs it with onnxruntime-web (Chrome: 20 tokens/s on WebGPU, 4-5 on
WASM, matching Python token for token); both sound engines in JavaScript in
an AudioWorklet (same samples as Python; the user heard both, good); and
the site, web/index.html (`sonify web`): load once (stored in the browser),
type or pick a prompt, hear it live in either style with the text shown as
it sounds. Checked in headless Chrome (`sonify.site_check`): every token at
its clock time, the same notes as Python's render. Live since 2026-12-02 at
https://sonify.mattdeeds.com (Cloudflare Pages, project llm-sonify; the
model on Hugging Face, mdeeds/llm-sonify-qwen3-0.6b-onnx); redeploy with
`python -m sonify.deploy`. The site now looks like the infographic, with a
live score of the last tokens heard, and can play a MIDI synth (Web MIDI).
The source is mirrored, public and MIT, at github.com/mattdeeds/llm-sonify
(`git subtree push` from nursery; nursery stays the working copy).

## Next
- [ ] Try the live site in Chrome (and another browser), both styles #hands
- [ ] Try MIDI out with a real synth or a DAW (IAC Driver) #hands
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
- [x] 2026-12-02 Browser version: live mode on a web page, https://sonify.mattdeeds.com
