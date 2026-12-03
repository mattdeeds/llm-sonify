# llm-sonify

This project came about by taking the idea of bio-sonification, translating an organism’s bio-signals into sound or music, and seeing if you could apply it to language models. Here the "bio-signal" is a small language model thinking. Using Qwen3-0.6B, each token the model generates becomes sound: how sure it is, which candidates it weighed, how hard each layer of the network worked, how far back it looked, and how far its state moved. Everything runs locally in your browser (622 MB model download on first use).

Instead of having a model write MIDI notes or control a DAW, this is more like sticking probes in its "brain" and letting those signals make the sound. Apart from the sound settings, the only control you have is the prompt.

The readout mode is built so you can hear by ear how the model is behaving, but it isn't very musical. The ambient mode aims to be more musical and pleasant to listen to. It's fun to try different prompts to coax more musical structures out of it; prompts that make it repeat itself work especially well.

On the site you can also edit some of the settings behind the sounds, or send the notes to your DAW or hardware synths over Web MIDI.

Try it at **https://sonify.mattdeeds.com**

## Setup

```sh
git clone https://github.com/mattdeeds/llm-sonify && cd llm-sonify
uv sync                       # torch, transformers, numpy, scipy, matplotlib, sounddevice, python-osc
uv sync --extra web           # also onnx, onnxruntime, playwright: the browser version
```

The model (`Qwen/Qwen3-0.6B`, 1.4 GB) comes from the Hugging Face cache and is
downloaded on first use. It runs on the CPU, which is faster than MPS here
(26 vs 21 tokens/s with hidden states and attention weights).

## Run

```sh
uv run sonify live                     # type prompts, hear them as they are generated
uv run sonify live --style ambient     # the same, as ambient music (see "Ambient style")
uv run sonify "The capital of France is" --live                       # one prompt, live
uv run sonify "The capital of France is" --out out/france.wav --plot   # capture + render + PNG
uv run sonify examples                 # the six contrast prompts -> examples/
uv run sonify examples --sample        # the same, sampled (T=0.8, seed 0) -> examples/sampled/
uv run sonify render examples/loop.jsonl --out /tmp/loop.wav --plot    # re-render a trace (no model needed)
uv run sonify capture "prompt" --table # per-token table + shape/range checks
uv run sonify features trace.jsonl     # print a trace's control values
uv run sonify calibrate                # rebuild calibration/ (~2.5 min)
uv run sonify export-onnx              # the browser version's model graph (see "Browser version")
```

Useful flags: `--mapping my.toml` (only the keys you change), `--model`,
`--max-new-tokens`, `--sample`, `--seed`, `--chat`, `--tokens-per-sec`, `--onnx q8`.
Live only: `--audio-device Scarlett` (name substring or index, see
`uv run python -m sounddevice`), `--pace real`, `--osc host:port`, `--no-osc`,
`--out` (records what plays).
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

## Ambient style

`--style ambient` plays the same signals as music instead of as a readout:
a voice-led melody over a pad in D dorian, at 2 tokens/s with rests at
punctuation, chords that move when the text moves and come home at each full
stop, a tempo-synced echo and a long reverb. Every setting is in
[`ambient.toml`](ambient.toml), loaded on top of mapping.toml.

```sh
uv run sonify live --style ambient           # type prompts, hear them as they are generated
uv run sonify examples --style ambient       # the contrast set -> examples/ambient/ (from the saved traces)
uv run sonify "The capital of France is" --style ambient --out out/france_ambient.wav --plot
```

| Signal | Ambient |
|---|---|
| Chosen token | The melody note. A token always gets the same scale degree; the octave nearest the last note keeps the line close. Content words are held notes; function words ("the", "of", "is"), the rest of a split word and symbols are short, quiet notes that leave the held note ringing; spaces play nothing. |
| Punctuation | `. ! ?` is a cadence: the melody lands on the tonic, the chord goes home, and a rest follows (two token lengths). `, ; :` and newlines are breaths (one token length; a blank line two). |
| Entropy | Sure tokens land on the chord's tones, struck, bright and dry. Unsure tokens keep their own degree, often off the chord, and swell in softly and dissolve into the reverb. |
| Top-6 candidates | A halo: the other candidates as quiet, high chord tones, louder the more evenly the model is split. Silent when one word is obvious. |
| Surprisal | A soft chime an octave above the note. |
| Layer activity | The pad's four voices (bass root, fifth, third, 9th): level and brightness. |
| Attention reach | Echo send and feedback (a dotted-eighth ping-pong) and reverb. Above 0.8 (the tokens live mode underlines), a quote: the note that sounded where the model looked back to, softly, an octave up, on the off-beat and on the other side. |
| Drift | When the chord changes (Dm, G, F, C): drift builds up and the chord moves on, every 8 s or so; a full stop brings it home, and the next change picks up where it left off. A loop holds one chord. A switch (into French, into code) changes key. The plot labels each chord. |

The notes panel of each plot marks held word notes (dots on the melody line),
quotes (green circles), cadences (dotted green lines) and key changes (solid).

In live mode each prompt starts as an offline render does (home key and
chord, the melody mid-range, nothing to recall), so `--timing played`
re-renders it sample for sample, apart from the previous prompt's tail
under its start. The default clock pace suits it; `--pace real` plays the whole answer as a
fast flurry that then rings out. It adds three OSC messages for the melody,
the harmony and the quotes (see OSC below). Design notes and measurements:
docs/plan.md, "Ambient style".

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

## Live mode

`sonify live` loads the model once (about 6 s), then plays each prompt you
type. Tokens print as their sound reaches the speakers: colour is entropy
(green sure, red unsure), bold is a surprisal accent, underline is recall
(reach above 0.8); the prompt itself prints dim during the intro sweep.
Ctrl-C stops the current answer (the echo rings out), Ctrl-C twice or Ctrl-D
quits. Type `\n` for a newline in a prompt.

Pacing (`[live].pace`):
- `clock` (default) sounds like the offline renders: the prompt sweep, then
  4 tokens/s (ambient: 2 tokens/s, with rests at punctuation). Generation
  runs at ~20 tokens/s and queues ahead; if it ever falls behind, the clock
  waits for the next token rather than bunching up.
- `real` plays each token as soon as it is generated: a fast flurry, the
  model's own tempo.

Each prompt's trace goes to `out/live/` with the time each token played and
the style, so `sonify render out/live/<trace>.jsonl --timing played --plot`
gives the plot and a re-render of exactly what you heard (same samples,
checked), in the style it played in.

### OSC

Live mode sends OSC (UDP, `127.0.0.1:9000` by default, `[live.osc]`), each
message timed to when its sound is heard (within about 15 ms). Use it to
drive VCV Rack, SuperCollider or anything else alongside the built-in synth.

| Address | Arguments | When |
|---|---|---|
| `/sonify/start` | prompt (s) | a prompt is sent |
| `/sonify/token` | index (i), text (s), is_prompt (i), note (f, MIDI; -1 if the token plays no note), p (f), entropy, surprisal, accent, drift, reach (f, 0-1) | each token, as its chord starts |
| `/sonify/chord` | note, level, note, level, ... (f) | each token: the notes the synth plays, top candidate first (ambient: the melody note, then the halo) |
| `/sonify/accent` | level (f), note (f, MIDI) | a surprisal accent |
| `/sonify/melody` | note (f, MIDI), level (f), role (s: `word` or `light`), hold (f, s) | ambient: each melody note. A word note rings until the next word note (hold 0); a light note is released after `hold` |
| `/sonify/harmony` | chord (s, e.g. `Dm`), change (s: `start`, `chord`, `key` or `cadence`), key tonic (f, MIDI), pad notes (f, MIDI, bass first) | ambient: at each prompt's first token and whenever the chord or key changes |
| `/sonify/recall` | note (f, MIDI), level (f), source index (i, the quoted token's `/sonify/token` index) | ambient: a quote, when it sounds (half a token after its token) |
| `/sonify/ctl/<name>` | value (f, 0-1) | ~47 Hz: the smoothed controls the synth uses. `entropy`, `surprisal`, `drift`, `band0`-`band3`, `reach`, `reach0`-`reach3`, `reach_abs`, `far`, `attn_ent0`-`attn_ent3` |
| `/sonify/end` | stop reason (s) | the answer ends |

## Browser version

A web page where a visitor types a prompt and hears live mode, with the
model running in their browser (no server): `web/index.html`. Ready-made browser
builds of Qwen3 only output logits, so the project exports its own graph:
`sonify/onnx_model.py` writes Qwen3's forward step, with the trace features
computed inside it, as ONNX, then quantizes it to fit a download. The same
file runs in Python's onnxruntime, so it can be checked against PyTorch and
heard here before any web work.

Phase 1 (done): 8-bit weights, 622 MB, sound like the PyTorch model (control
values within 0.004 on a 0-1 scale, the same ambient chords, 99.5% the same
melody notes). 4-bit (484 MB) changes them audibly and makes the model
worse (the French example stops translating). The 8-bit graph uses
PyTorch's calibration.

```sh
uv sync --extra web                    # onnx, onnxruntime, onnxscript, playwright
uv run sonify export-onnx              # onnx/ (not in git): fp32 graph (3 GB), then q4 and q8
uv run sonify examples --onnx q8       # examples/onnx-q8/ (add --style ambient for ambient/)
uv run sonify live --onnx q8 --style ambient   # live, from the graph (the CPU runs it at ~4 tokens/s)
uv run python -m sonify.onnx_compare q8        # vs PyTorch -> examples/onnx-q8/compare.md
```

`--onnx` works with any command that captures.

Phase 2 (done): the graph runs in the browser. `web/js/engine.js` is a Web
Worker with onnxruntime-web (WebGPU, or WASM on the CPU) and a JS port of the
capture's per-token records. On this Mac, Chrome runs it at about 20
tokens/s on WebGPU and 5 on WASM, and both match Python's onnxruntime token
for token.

Phase 3 (done): both sound engines in JavaScript (`web/js/sound/`), played by
an AudioWorklet. They render the six examples the same as Python, sample for
sample (no 16-bit sample differs; through Chrome's float32 audio path, a few
hundred samples per minute are one step away). The bench page plays the last
run in either style.

Phase 4 (the site): `web/index.html` loads the model (a 622 MB download the
first time, then from the browser's Cache API), and plays any prompt live in
either style, as `sonify live` does: the prompt sweep, then the clock pace,
generation running ahead. The text shows as it is heard (colour = entropy,
bold = accent, underline = recall). The six contrast prompts are one click
away; Stop (or Esc) lets the echo ring out; each answer's trace downloads as
JSONL for `sonify render x.jsonl --timing played`. In headless Chrome every
token plays at its offline clock time and the worklet plays the same notes
as Python's render of the same trace.

Below the player (styled after `docs/infographic.html`): the score, the last
16 tokens heard drawn live (one lane per measurement, the notes the engine
played), the patch (each measurement, plainly and then exactly, over a
diagram of where in the model it is read, and what it drives in the chosen
style), the two clocks and, at the bottom, **settings**: a few of each
mapping's parameters, editable (a copy of the style's config, kept in the
tab; the engine is built again from it at the next Play). **MIDI out** (Web MIDI: Chrome, Edge, Firefox) sends the
notes the engine plays to a MIDI port, stamped with the time they are heard:
channel 1 the melody, 2 the other guesses, 3 surprise, 4 recall, 5 the pad
(or all on channel 1), plus CC1 unsure, CC16-19 the layer bands, CC20
drift, CC91 reach; the built-in sound can be muted. On a Mac the IAC Driver
(Audio MIDI Setup) reaches a DAW. The fonts are in `web/fonts/` (OFL).

```sh
uv run sonify web                      # serve web/ at http://localhost:8000/ (bench: /bench.html)
uv run sonify site --out DIR --model-url URL   # the site to deploy (model/, _headers); no URL: copy the graph in
uv run python -m sonify.web_check      # the model: headless Chrome vs Python -> examples/web-q8/check.md
uv run python -m sonify.sound_check    # the sound: JS and the worklet vs Python -> examples/web-q8/sound.md
uv run python -m sonify.site_check     # the site, live, both styles -> examples/web-q8/site.md
```

Live at **https://sonify.mattdeeds.com**: the site on Cloudflare Pages
(project `llm-sonify`), the graph on Hugging Face
([mdeeds/llm-sonify-qwen3-0.6b-onnx](https://huggingface.co/mdeeds/llm-sonify-qwen3-0.6b-onnx)).
To redeploy after a change (needs `hf auth login` and `wrangler login`):

```sh
uv run python -m sonify.deploy         # the graph (only if it changed), then the site, pinned to the graph's commit
```

Hosting needs two headers (COOP `same-origin`, COEP `require-corp`, in the
`_headers` file `sonify site` writes): without them WASM runs on one thread,
1.4 tokens/s, below the ambient pace. WebGPU (~20 tokens/s) doesn't need them.
The site's scripts go in `js-<hash>/` (the hash of their contents), so a
deploy changes their URLs: mattdeeds.com's zone has browsers keep `.js` files
for 4 hours, which once served a visitor the old audio code after a fix.

Numbers and decisions: [`docs/plan.md`](docs/plan.md), "Browser version".

## How it works

```
capture.py   model -> trace JSONL (one record per token: entropy, surprisal, top-k,
             per-layer update norms, attention reach/far/entropy/sink, drift)
calibrate.py 22 varied prompts x (greedy, sampled) -> calibration/<model>.npz
features.py  trace + calibration -> controls in [0, 1] -> smoothed tracks
synth.py     block-based numpy synth (chord, noise, pluck, drones, delay, FDN reverb, limiter),
             and the Player: the synth plus a schedule of timed token events and controls
live.py      generation process -> normalize -> schedule on the Player -> sounddevice + OSC
plot.py      PNG: controls + token text + bus levels + spectrogram
examples.py  the contrast set and its measurements
onnx_model.py   the browser version's graph: model step + features as ONNX, quantizing, OnnxCapturer
web.py, web/    the browser version: local server, site build; index.html + site.js (the site),
                score.js (its pictures), tune.js (its settings), midi.js (MIDI out), engine.js (worker), capture.js
                (records), bench.html, sound/ (the engines in JS, the AudioWorklet and its live
                scheduler)
cli.py       sonify ...
```

Generation and playback are decoupled: each token gets a time on a playback
clock (`[playback]`: tokens/s or BPM) and the Player renders whatever is due,
block by block. Offline, the whole trace is scheduled up front; live, tokens
are scheduled as the generation process sends them. Both run the same code,
so a live session and its offline re-render are the same samples.

Design notes, decisions and the gotchas found on the way (post-norm hidden
states, the attention sink, massive-activation dimensions, reach growing with
context length) are in [`docs/plan.md`](docs/plan.md).

## Licence

MIT ([`LICENSE`](LICENSE)). The model is Qwen3-0.6B by the Qwen team, Apache 2.0;
the site's fonts (`web/fonts/`) are under the SIL Open Font License.
