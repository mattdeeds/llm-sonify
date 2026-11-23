---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-11-23
---

Sonify Qwen3-0.6B's internals while it generates: entropy, surprisal, top-k,
per-layer-band activity, attention reach, drift. All five phases work:
`sonify live` plays prompts as they are generated (sounddevice + OSC out),
`sonify "prompt" --out x.wav` renders offline, and `sonify examples` renders
the six contrast prompts to examples/ (WAVs regenerate, not committed). The
README has the mapping, a listening guide and the OSC addresses.

## Next
- [ ] Listen to the phase 4 renders and say what reads and what doesn't #hands
- [ ] Try `sonify live` on the speakers or the Scarlett #hands
- [ ] Stretch goals (SAE feature motifs; weights as wavetables) only if asked

## Milestones
- [x] 2026-11-21 Per-token capture with sanity checks
- [x] 2026-11-21 Calibration and normalized control signals
- [x] 2026-11-21 Contrast renders in examples/
- [x] 2026-11-23 Live mode on the Mac
