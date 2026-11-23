---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-11-23
---

Sonify Qwen3-0.6B's internals while it generates: entropy, surprisal, top-k,
per-layer-band activity, attention reach, drift. All five phases work, and by
ear the mappings read clearly in live mode. `sonify live` plays prompts as
they are generated (sounddevice + OSC out), `sonify "prompt" --out x.wav`
renders offline, and `sonify examples` renders the six contrast prompts to
examples/ (WAVs regenerate, not committed). The README has the mapping, a
listening guide and the OSC addresses; docs/infographic.html is a one-page
visual explainer. Now adding a second, musical style (`--style ambient`,
ambient.toml) in four phases; phases 1-3 (melody and timbre; harmony from
drift, chord tones, candidate halo; phrasing: cadences and rests at
punctuation, short function words, recall quotes) are done. The readout
stays the default and bit-identical.

## Next
- [ ] Listen to examples/ambient/ (ambient phase 3: cadences, rests, quotes) #hands
- [ ] Ambient phase 4: live mode, OSC /melody and /harmony, docs
- [ ] Stretch goals (SAE feature motifs; weights as wavetables) only if asked

## Milestones
- [x] 2026-11-21 Per-token capture with sanity checks
- [x] 2026-11-21 Calibration and normalized control signals
- [x] 2026-11-21 Contrast renders in examples/
- [x] 2026-11-23 Live mode on the Mac
- [x] 2026-11-23 Mappings checked by ear in live mode
