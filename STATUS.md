---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-11-21
---

Sonify Qwen3-0.6B's internals while it generates: entropy, surprisal, top-k,
per-layer-band activity, attention reach, drift. Capture and calibration work
(phase 3 of 5): `sonify capture`, `sonify calibrate`, `sonify features` turn
a prompt into smoothed control signals in [0, 1]. Recall prompts light up the
reach control (0.9-1.0 on the recalled tokens).

## Next
- [ ] Phase 4: offline synth, render the six contrast prompts, plots #agent
- [ ] Listen to the phase 4 renders and say what reads and what doesn't #hands
- [ ] Phase 5: live mode, sounddevice + OSC out #agent

## Milestones
- [x] 2026-11-21 Per-token capture with sanity checks
- [x] 2026-11-21 Calibration and normalized control signals
- [ ] Contrast renders in examples/
- [ ] Live mode on the Mac
