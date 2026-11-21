---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-11-21
---

Sonify Qwen3-0.6B's internals while it generates: entropy, surprisal, top-k,
per-layer-band activity, attention reach, drift. Offline rendering works
(phase 4 of 5): `sonify "prompt" --out x.wav` and `sonify examples` render
the six contrast prompts to examples/ (WAVs regenerate, not committed). The
README has the mapping and a listening guide.

## Next
- [ ] Listen to the phase 4 renders and say what reads and what doesn't #hands
- [ ] Phase 5: live mode, sounddevice + OSC out #agent

## Milestones
- [x] 2026-11-21 Per-token capture with sanity checks
- [x] 2026-11-21 Calibration and normalized control signals
- [x] 2026-11-21 Contrast renders in examples/
- [ ] Live mode on the Mac
