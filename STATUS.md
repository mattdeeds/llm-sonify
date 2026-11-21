---
title: llm-sonify: hear a local LLM think
state: active
detail: docs/plan.md
updated: 2026-11-21
---

Sonify Qwen3-0.6B's internals while it generates: entropy, surprisal, top-k,
per-layer-band activity, attention reach, drift. Capture works (phase 2 of 5):
`sonify capture "prompt" --table` writes a per-token trace and passes the
shape/range checks.

## Next
- [ ] Phase 3: calibration over ~20 prompts, robust per-layer normalization #agent
- [ ] Phase 4: offline synth, render the six contrast prompts, plots #agent
- [ ] Listen to the phase 4 renders and say what reads and what doesn't #hands
- [ ] Phase 5: live mode, sounddevice + OSC out #agent

## Milestones
- [x] 2026-11-21 Per-token capture with sanity checks
- [ ] Contrast renders in examples/
- [ ] Live mode on the Mac
