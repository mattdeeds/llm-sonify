# llm-sonify

Bio-sonification, but the biosignal is a small language model thinking. While
Qwen3-0.6B writes, each token's internals become sound: how sure it is, which
candidates it weighed, how hard each depth of the network worked, how far back
it looked, and how far its state moved. The aim is a sound you can learn to
read by ear: confident or unsure, recalling, switching topic, stuck in a loop.

## Setup

```sh
cd audio/experiments/llm-sonify
uv sync                       # torch, transformers, numpy, scipy, matplotlib, sounddevice, python-osc
```

The model (`Qwen/Qwen3-0.6B`, 1.4 GB) comes from the Hugging Face cache and is
downloaded on first use. It runs on the CPU, which is faster than MPS here
(26 vs 21 tokens/s with hidden states and attention weights).

## Run

```sh
uv run sonify "The capital of France is" --out out/france.wav --plot   # capture + render + PNG
uv run sonify examples                 # the six contrast prompts -> examples/
uv run sonify examples --sample        # the same, sampled (T=0.8, seed 0) -> examples/sampled/
uv run sonify render examples/loop.jsonl --out /tmp/loop.wav --plot    # re-render a trace (no model needed)
uv run sonify capture "prompt" --table # per-token table + shape/range checks
uv run sonify features trace.jsonl     # print a trace's control values
uv run sonify calibrate                # rebuild calibration/ (~2.5 min)
```

Useful flags: `--mapping my.toml` (only the keys you change), `--model`,
`--max-new-tokens`, `--sample`, `--seed`, `--chat`, `--tokens-per-sec`.
Every sound parameter is in [`mapping.toml`](mapping.toml); `[enable]` turns
single mappings off so you can hear the others alone.

## What you hear

Controls run from 0 to 1, where 0.5 is "typical text" (each signal is ranked
against 2,816 calibration tokens). Every control is smoothed with its own
attack and release.

| Signal | Sound | Listen for |
|---|---|---|
| **Entropy** of the next-token distribution | **Timbre purity** of the chord. Sure: a soft, warm FM sine. Unsure: detuned copies, bell-like inharmonic partials, clangorous FM, and a hiss of band-passed noise. | Clean tones = the model knows. Rough, noisy, beating tones = it is guessing. The headline mapping. |
| **Top-k candidates** (k = 6) | A **chord**: one note per candidate, level ~ probability, the chosen token slightly louder. Pitch is a hash of the token id into A minor pentatonic (A3-A6), so a token always plays the same note. | One clear note = one obvious next word; a cluster = several live options. Repeated text = repeated melody. |
| **Surprisal** of the chosen token | A woody **pluck** an octave above the chosen note, for tokens in the top 20% of surprisal. | Clicks where the model picked something it didn't expect. Rare with greedy decoding (it always picks the favourite); common with `--sample`. |
| **Layer activity** (update norm per layer, 4 bands of 7 layers) | Four **drones**, early layers low (A1, E2, A2, E3). Activity raises each drone's level and opens its lowpass. | The top drone (late layers) swells on content and answer words (capitals, names), and dims on "of", "is", ".". |
| **Attention reach** (how far back the most far-looking head in the late layers attends, corrected for context length) | **Echo**: ping-pong delay send, feedback and delay time, plus reverb send. | Echo swells when the model recalls something from far back: a name, a number, the source sentence of a translation, the previous turn of a loop. |
| **Drift** (how far the mid-layer state moved from the running average of the last ~10 tokens) | **Stereo jumps** of the chord (only above 0.6) and faster **beating** between the drone copies. | Jumps at a switch: a new language, a new section, a new sentence. A loop freezes it (no movement at all). |

## Listening guide: the contrast set

All rendered at 4 tokens/s after a short intro sweep of the prompt. Plots
next to each WAV show the controls over the token text, the bus levels and a
spectrogram. `examples/summary.md` has the numbers.

| File | Prompt | What it does |
|---|---|---|
| `confident.wav` | "The capital of France is" | Paris, then a list of capitals. Unsure only at each new country; clean on every capital, where the top drone swells. |
| `madeup.wav` | "...1987 Nobel Prize in Underwater Basket Weaving was" | The roughest: 48% of tokens unsure (19% for confident), 7 dB more noise, 16 accents. Then it gets stuck on "K. K. K." and the roughness drains away as the loop locks in. |
| `recall.wav` | A paragraph that names Theodora Vance, then asks for the name | Echo swells on "Theodora Vance" (2.5-3.5 s) and again when the name comes back (~11 s). |
| `code.wav` | "def fibonacci(n):" | Clean and echoey: low entropy, high reach (it copies `return`, `fibonacci(n`). |
| `french.wav` | "English: ... French:" | Stereo jump and a rough burst at the switch into French, at each "Answer:", and at the switch to code; very clean while it repeats its own French. |
| `loop.wav` | "Row, row, row your boat... Merrily, merrily," | Stuck on ", merrily": a four-note ostinato, almost no noise, stereo frozen, echo building to full. |

## How it works

```
capture.py   model -> trace JSONL (one record per token: entropy, surprisal, top-k,
             per-layer update norms, attention reach/far/entropy/sink, drift)
calibrate.py 22 varied prompts x (greedy, sampled) -> calibration/<model>.npz
features.py  trace + calibration -> controls in [0, 1] -> smoothed tracks
synth.py     block-based numpy synth (chord, noise, pluck, drones, delay, FDN reverb, limiter)
plot.py      PNG: controls + token text + bus levels + spectrogram
examples.py  the contrast set and its measurements
cli.py       sonify ...
```

Generation and playback are decoupled: capture records a trace, then the
renderer places tokens on a playback clock (`[playback]`: tokens/s or BPM).

Design notes, decisions and the gotchas found on the way (post-norm hidden
states, the attention sink, massive-activation dimensions, reach growing with
context length) are in [`docs/plan.md`](docs/plan.md).
