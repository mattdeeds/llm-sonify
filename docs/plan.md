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
| Location | `nursery/audio/experiments/llm-sonify`; since 2026-12-02 mirrored to github.com/mattdeeds/llm-sonify (public, MIT) | The two-tier rule for young projects; the site links its source |

## Pipeline

capture.py -> trace JSONL -> features.py (+ calibration JSON) -> control signals in [0, 1] -> synth.py (offline WAV) or live.py (sounddevice + OSC) ; plot.py for checking.

A trace record describes the forward pass that *chose* a token: the
distribution it came from, per-layer residual updates at that query position,
where its attention went, and the drift of the final residual from the
previous position. Prompt tokens get teacher-forced records (phase "prompt").
`attn_peak` (added 2026-11-23, ambient phase 3) is, per layer, the key position
that the furthest-looking head weights most: where the model looked back to.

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
- Massive activations: dims 13, 35, 2 (and weakly 277) each carry 14-20% of
  some layers' update energy, against a uniform share of 0.1%; in layers 24-25
  dim 13 alone is ~50% of the update norm at the median. Capture now finds
  these at load (any dim above 50x uniform share in its worst layer) and leaves
  them out of `layer_delta`, `layer_rel` and drift; `layer_delta_full` keeps
  everything. Without this the late-layer drone would mostly follow dim 13.

## Normalization (phase 3)

`sonify calibrate` runs 22 varied prompts (none of the contrast prompts),
greedy and seeded-sampled, 64 new tokens each: 2816 generated tokens. It saves
the raw per-token arrays (`calibration/<model>.npz`), so bands and reach
settings can change without recalibrating, plus a summary JSON and a PNG.

| Control | Pre-CDF value |
|---|---|
| `entropy`, `surprisal`, `drift` | the raw value |
| `band0..3` | per-layer robust z of the update norm (median/IQR per layer), averaged over the band |
| `reach`, `reach0..3` | per layer, log1p(reach) minus a robust fit a + b*log1p(position), over the residual IQR; `reach` averages the late half of the layers |
| `reach_abs` | log1p(raw reach), trend left in: context length, for delay time |
| `far`, `attn_ent0..3` | share of attention beyond 24 tokens; robust z of attention entropy |
| `accent` | surprisal's CDF above `accent_threshold` (0.8), rescaled to [0, 1] |

Each pre-signal then goes through its calibration CDF (mid-rank, pinned to 0
and 1 at the calibration extremes), so 0.5 is typical text. `ControlTrack`
smooths per-token values on the playback clock with separate attack and
release, in closed form (matches a 48 kHz one-pole to 1.5e-4).

Findings:
- Raw reach is close to proportional to position (log-log slopes 0.65-0.92
  for the head mean). Correlation of log reach with log position is 0.95 raw
  and -0.02 after detrending.
- For recall, the furthest-looking head (`attn_reach_max`) in the late half
  of the layers works best: averaging over heads dilutes the one head that
  copies. On two held-out recall prompts the reach control is 0.99-1.00 on
  "Theodora Vance" and 0.90-0.92 on the safe code "7319", then 0.16-0.46 on
  the tokens after. Early bands go *negative* on the first recalled token.
- With massive dims excluded, `band3` (layers 21-27) picks out answer tokens:
  Rome 0.77, Madrid 0.83, Beijing 0.77 vs about 0 on "of", "is", ".".
- Under greedy decoding the accent rarely fires (chosen token = mode); it
  fires on sampled runs. Phase 4 renders both.

## Sound (phase 4)

One block-based Engine (synth.py) serves offline and live. Mapping and
listening notes are in the README; every parameter is in mapping.toml.

Findings:
- The spec's drift (final layer vs previous token) jumps on nearly every
  token, so it can't mark a switch. Added `drift_ctx`: the mid-layer (2/3
  depth) residual against a running average (decay 0.9) of earlier positions.
  At the five switches in the French example (into French, two "Answer:",
  into code) its z-score is 1.2-1.6, against -0.2-1.1 for the spec's
  version. In a loop it drops to ~0.01. It is the default drift source.
- "All work and no play makes Jack a dull boy" x2 doesn't loop on Qwen3-0.6B
  (it explains the phrase). Row-row-row with "Merrily," x4 does: it gets
  stuck on ", merrily" instead of "life is but a dream".
- Sampling (T=0.8) makes even the France prompt wander, and its entropy
  control matches the made-up prompt's (0.68 vs 0.67). Greedy is the
  default; the sampled set is for hearing accents.
- A -1.2 dBFS sample-peak ceiling let a true peak reach -0.93 dBFS; the
  ceiling is now -1.5 (worst true peak -1.16 over 12 renders).
- Offline renders run at ~7x real time on the M3 Pro.

## Live (phase 5)

`sonify live` / `sonify "prompt" --live`. The model runs in a spawned child
process and streams records over a queue; the main process normalizes each
record, gives it a playback time and schedules it on a `Player` (synth.py:
the Engine plus timed events and streaming control tracks). The sounddevice
callback renders blocks; a dispatcher thread sends OSC and prints tokens at
each block's DAC time. render_trace now drives the same Player.

Verified (2026-11-23, Scarlett 4i4 out 1/2 recorded on loopback inputs 5/6):
- Offline renders are bit-identical before and after the Player refactor
  (all six contrast prompts).
- The live output equals `render_trace(trace, mode="played")` sample for
  sample (France, recall, French at real pace).
- The loopback matches what was sent at -78 to -86 dB residual (median per
  100 ms) with unity gain; the only mismatches are the 150 ms master fade-in.
  No dropouts.
- OSC: every played token arrives in order, within +-18 ms of its t_play.
- Audio callback load (1024-frame callbacks, 86 ms latency): mean 20-35%,
  worst 47-122% in clock pace; 0 underflows. Generation runs at 19-23
  tokens/s in the child while playing (26 alone).

Gotchas found:
- The trace header stored `torch.__version__`, a `TorchVersion` (str
  subclass). Unpickling it in the parent imported torch: a 0.8 s GIL stall
  that dropped audio on the first prompt. Now `str()`.
- The first forward with KV cache and attention weights takes ~1 s and loads
  all cores; the worker warms up with a 2-token run before "ready".
- The cyclic GC: `gc.freeze()` after setup in both processes, GC off during
  a prompt, freeze (not collect) after it. A full collection after a prompt
  stalled the callback 80 ms, mid-tail.
- Control tracks must exist from t=0: the Engine's defaults (band 0.5) made
  the drones louder before the first token, then jump.
- `spawn` re-imports the main module: module-level code in a script that
  starts live mode must sit under `if __name__ == "__main__"`.
- PortAudio reported no underflow for a 95 ms callback that did drop audio;
  the loopback is the real check.

## Ambient style (2026-11-23)

The readout sound (mapping.toml) is tuned for hearing each signal, and the
user confirmed it reads clearly. It isn't very musical, so a second style,
`--style ambient` (ambient.toml, sonify/ambient.py), says the same signals in
a musical vocabulary. The readout stays the default and bit-identical.

Why the readout is discordant (measured on the six example traces):
- The chosen token's note is a hash over three octaves: it moves ~12
  semitones per token, 24-51% of moves are over an octave, 10-24% are steps.
- Each token's six candidates scatter over ~28 semitones, with no harmony.
- Uncertainty is shown as damage: inharmonic partials and FM, detuned copies,
  noise, an inharmonic pluck, drift detuning the drones, a gliding delay.
- Every token is 250 ms: no phrasing. The loop sounds the most musical
  despite the biggest leaps, because it repeats.

Choices (user, 2026-11-23): Eno-like (soft mallet/FM piano, warm pad, long
reverb), ~2 tokens/s (60 BPM eighths), the built-in synth (OSC lets VCV Rack
take over later).

| Signal | Ambient |
|---|---|
| Chosen token | Melody: a hash picks a degree of a 7-note mode (same token, same degree); the octave nearest the previous note keeps the line close. FM electric piano, harmonic partials only. |
| Entropy | Blur (phase 1): unsure notes swell softly, darker, drier level, more reverb. Tension (phase 2): sure tokens snap to chord tones, unsure keep an off-chord degree. |
| Top-6 | Phase 2: a quiet high halo of chord tones, louder the more evenly split. |
| Surprisal | A harmonic chime an octave up. |
| Layer bands | A pad on the chord's tones (root, fifth, third, colour), level and brightness per band. |
| Reach | Tempo-synced ping-pong (no glide) and reverb send; phase 3: strong recall replays the note that sounded where the model looked back. |
| Drift | Phase 2: harmonic rhythm. Low drift holds the chord, above 0.6 moves to the next one, a big switch changes key. |
| Punctuation | Phase 3: a full stop cadences to the tonic with a rest; comma and newline are breaths. |

Phases (stop after each):
1. Melody, timbre, synced echo, over one held chord. Done 2026-11-23.
2. Harmony: progression from drift, key changes, candidate halo, entropy as tension, pad follows the chord. Done 2026-11-23.
3. Phrasing: cadences and rests, note lengths by token role, recall imitation. Done 2026-11-23.
4. Live (`sonify live --style ambient`), OSC `/melody` and `/harmony`, README. Done 2026-11-24.

Phase 1 results (examples/ambient/, from the readout's saved traces):
- D dorian, held chord D2 A2 F3 E4. Melody D4-A5, legato (each note fades
  over 450 ms when the next starts).
- Melody moves 2.9-3.5 semitones per token (readout 10.4-14.2), never more
  than 10, 33-51% steps; 100% of notes in the key; spectral flatness 0.000
  (readout 0.002-0.012).
- Roughness (Plomp-Levelt, examples.roughness) 0.048-0.066 vs the readout's
  0.068-0.095. The metric grows with the number of simultaneous notes (a
  low D minor triad scores above a minor second), so read it as relative.
  Two findings from it: notes ringing over each other in steps were the main
  source (legato cut ~15%), and a melody sitting on the pad's top voice was
  the next (moving the range up cut ~25% more).
- Entropy still reads: reverb minus dry melody is +0.3 dB for madeup and
  -0.3 dB for recall vs -5 to -7 dB for the confident prompts. Reach still
  reads: echo bus -22.5 dB for loop, -25 for code and french, -28 to -30 for
  the others.
- Offline ambient renders run at ~10x real time; readout renders unchanged.

User, after phase 1: nothing sounds discordant, the sound is good as is, D
dorian suits it; 2 tokens/s may be a little busy (phase 3's rests and short
function words should help).

Phase 2 results:
- Drift above 0.6 is common (30-60% of tokens, none in the loop), so a
  threshold would just change chords on a timer. Instead each generated
  token's drift above 0.5 accumulates, and the chord moves on at a total of
  1.5 once it has lasted 4 s. Result: 3-4 chord changes per prompt (about
  every 8 s), none in the loop. Progression Dm G F C (i IV III VII).
- Key changes at drift >= 0.985 (8 s apart at least), toggling home <-> a
  fifth up: French at "météo" (the switch into French), "**Answer" and
  "```python"; code at its first token and at the comment. None elsewhere.
- Melody: sure tokens (entropy < 0.5) land on chord tones 100% of the time,
  unsure ones 28-42% (chance is 3/7), so uncertainty is heard as notes off
  the chord. Repeated text keeps its notes within a chord; across chords
  and keys it is re-harmonised and transposed.
- Halo level tracks entropy (r = 0.81-0.93 per prompt); about 10 dB under
  the melody when the model is unsure, silent when it copies (French repeat).
- Pad voice leading: the bass takes the root, the upper voices share the
  other tones in whichever order moves least (common tones hold, 1-5
  semitone steps), with no thirds below D3 and no minor 2nds or 9ths between
  voices (all 32 chord-to-chord voicings checked). Crossfades of 1.5 s;
  no crossfade ever reuses a sounding slot.
- Roughness 0.038-0.056 (phase 1 0.048-0.066, readout 0.068-0.095).

User, after phase 2: sounds good, go on to phase 3.

Phase 3 results:
- Token roles (sonify/phrasing.py, from the token's own text and the one
  before, so live and offline agree): `. ! ?` stop, a blank line paragraph,
  `, ; :` or a newline breath; content words are held "word" notes, function
  words / the rest of a split word / symbols are "light" (-7 dB, released
  after 160 ms, and they leave the word note ringing), spaces and a breath's
  bare punctuation play nothing. "Dr." and "K." count as stops (no lookahead).
- Rests ([playback].rest_*, token lengths; 0 in mapping.toml, so the
  readout's clock is unchanged and its renders stay bit-identical): 2 after a
  stop or a blank line, 1 after a breath. Generated tokens/s 1.42-1.68 (was
  2.0), melody onsets/s 1.1-1.6, held word notes/s 0.41-0.98.
- Cadence: a stop's note is the tonic, and the chord goes back to the first
  of the progression if it has lasted 2 s (else it holds into the next
  sentence). A stop never moves the chord forward by drift. Drift keeps
  accumulating across sentences and the next change picks the progression up
  where it left off, so each sentence goes out and comes home: confident is
  Dm G (.) Dm F (.) Dm C (.) Dm. An earlier try reset the drift total at each
  stop: confident then had one chord change in 9 sentences.
- Recall quote: needed a new capture field (`attn_peak`); the twelve example
  traces were recaptured and every other field is identical, so the readout
  renders are still bit-identical. At reach > 0.8 the engine replays the
  note of the token at that position (its scale degree in the current key,
  an octave up, half a token late, panned opposite, -17 dB scaled by how far
  reach is over 0.8; at least 8 tokens back). It finds the right sources:
  the second "Theodora Vance" quotes the prompt's; the French quotes its
  English source word by word (La<The, météo<weather, est<is,
  belle<beautiful, aujourd'hui<today), and so does the code comment; the
  loop's "merrily" quotes "row, row, row your boat" (48 quotes, a canon).
  Quotes per prompt: loop 48, french 18, recall 13, confident 8, code 5,
  madeup 4.
- Roughness 0.043-0.062 (phase 2 0.038-0.056). Without the pad, phrasing
  lowers it (loop 0.019 -> 0.009, confident 0.040 -> 0.018, code 0.029 ->
  0.022): the rise is the pad's own intervals heard in the rests (the metric
  is normalized by level), not the melody. Light notes ringing over the held
  note are not the cause (cutting the held note off is 0.001-0.006 rougher).
- French has 4 key changes now (was 3): with rests, "Answer:" after the
  first French line is more than 8 s after the switch into French, so it
  toggles back. Key changes toggle at each switch; they don't mark a language.
- Pad: 0-33 note changes per prompt, no crossfade ever takes a slot that is
  still sounding. A voice going back to a note still fading out now fades
  that slot back in (a safety net; it never happens in the examples).
- Live mode's OSC `/sonify/token` sent the readout's note for tokens that
  play nothing; phase 4 sends -1.

User, after phase 3: not too busy; the quotes sound good (the loop's canon
too); the cadences don't come too often.

Phase 4 results (live and OSC):
- Live mode needed no new path: the Player builds whichever engine the
  style names. What changed:
  - `resume()` (a new prompt) now restores a fresh engine's state: home key
    and first chord with no hold timers running, the melody mid-range, no
    recall history, the pad crossfading to its opening voicing. Before, it
    reset the harmony's timers to the prompt's start, so live mode would
    have held back changes an offline render makes (French's key change at
    "météo", 1 s into the answer, needs `min_key_hold_s` to have passed).
  - `warm()`: the chime waves (7 s each, ~10 ms to make) are made at start
    for the 20 notes the chime can play (~54 MB), not in the callback. In
    offline timing they were the slowest callbacks (64-92% of real time).
  - `[ambient.pad].fade_in_s` 0.8: after a prompt's pad has faded, the next
    prompt brings it back over ~1 s (the readout's drones take 50 ms).
  - OSC: `/sonify/melody` (note, level, role, hold), `/sonify/harmony`
    (chord, change, key tonic, pad notes; at each prompt's first token and
    each change), `/sonify/recall` (note, level, source index), and -1 as
    `/sonify/token`'s note for silent tokens. A quote's message goes out
    when the quote sounds, half a token after its token, so the dispatcher
    now holds events in a heap by DAC time instead of a FIFO.
  - Traces record the style (`end.play.style`); `sonify render` uses it
    unless `--style` says otherwise.
- Verified (2026-11-24, Scarlett 4i4 out 1/2 recorded on loopback 5/6):
  - Offline renders are bit-identical to before phase 4: the 6 readout and
    the 6 ambient examples.
  - France (clock, 40 tokens): live output == `render_trace(..., "played")`
    sample for sample; the loopback matches it (-152 dB median residual)
    except the 150 ms master fade-in.
  - The French prompt, then the recall paragraph, as one session (clock, 48
    tokens each): the first prompt is sample-identical to its re-render and
    the whole 77.7 s loopback matches. OSC: 209 `/token` in order, each note
    the played melody or -1 (103 silent); 106 `/melody` match the notes,
    levels, roles and holds of each prompt's own offline render (the second
    prompt's too, so `resume()` restores the state); 13 `/harmony` (each
    prompt's start and every change); 23 `/recall` with the right notes and
    sources, 249 ms after their token (expected 250, +-6 ms); `/token`
    within 7 ms of `t_play`.
  - Callback load (1024 frames, 86 ms latency): mean 31%, p99 47%, max 86%,
    0 underflows (readout, phase 5: mean 20-35%, worst 47-122%).
  - Real pace (France, 30 tokens, `--live --out --plot`): the recording and
    `sonify render --timing played` (style taken from the trace) differ by
    at most 1 LSB of dither.
  - `uv run sonify live --style ambient` in a pseudo-terminal: Ctrl-C stops
    the answer, the next prompt plays, Ctrl-D quits; no clicks.
- Gotchas:
  - The first session run had 4 audible glitches (0.2-0.3 s, callbacks up to
    338%). The cause was the test harness: python-osc's
    ThreadingOSCUDPServer, running inside the live process, starts a thread
    per message (~900/s with the ctl stream). With the receiver in its own
    process the same session is clean. Receive OSC in another process (VCV
    Rack, a separate script), never inside sonify's. The phase 5 checks used
    that harness too and were lucky.
  - Sending SIGINT to the process group of `uv run sonify live` from a
    script, with no terminal, delivers it twice (uv forwards it as well), so
    one "Ctrl-C" quits. A real terminal is fine (checked in a pty); for
    scripted tests, run `.venv/bin/sonify` or use a pty.

## Browser version (2026-11-25)

Goal: an llm-sonify web page. A visitor types a prompt, the model runs in
their browser and they hear live mode. No server: a static page, and prompts
never leave the visitor's machine. The user asked for it after ambient phase
4 ("they would use the live mode and listen").

| | Choice | Why |
|---|---|---|
| Model | Qwen3-0.6B, 8-bit (622 MB) | Keeps the mapping and calibration tuned by ear; another model would mean retuning. Phase 1: 4-bit (484 MB) changes the sound and the text, 8-bit doesn't. |
| Runtime | Our own ONNX export, run by onnxruntime-web (WebGPU, WASM fallback) in a Web Worker | The ready-made browser builds of Qwen3 (Transformers.js, WebLLM, wllama) output only logits, and their fused attention never produces the weights. Our graph computes the trace features inside, so each token comes out as a few hundred numbers. The same file runs in Python's onnxruntime, for calibration and for checking the browser. |
| Sound | The readout and ambient engines ported to JavaScript in an AudioWorklet | Checked sample for sample against Python's render, as before. |
| Hosting | A static page (e.g. GitHub Pages), weights on Hugging Face | GitHub Pages caps files at 100 MB. |
| Pace | Clock (ambient 2 tokens/s, readout 4) | Generation runs ahead and buffers, so even the WASM path keeps up. Real pace would depend on the visitor's GPU. |

Lost: OSC (browsers can't send UDP; Web MIDI could stand in). Phones aren't
promised: 0.6 GB of weights may get the tab killed. Desktop first.

Phases (stop after each):
1. Export and quantize, Python only. A wrapper runs Qwen3's forward step
   with explicit KV-cache tensors and eager attention, and computes the
   trace features in the graph. Export to ONNX, quantize the matmuls to 4
   and 8 bits. Checks: the fp32 export matches the PyTorch capture; the
   quantized features, teacher-forced on the six examples' tokens; recalibrate
   on the quantized model; render the six examples from it in both styles
   for A/B listening against the current renders. This is the go/no-go.
2. Inference in the browser: tokenizer and token loop in a Web Worker. The
   features match Python's onnxruntime for the same prompt; tokens/s on the
   Mac, WebGPU and WASM.
3. The audio engines in JavaScript, checked against Python's renders sample
   for sample.
4. The site: prompt box, coloured text in time with the notes, style switch,
   example prompts, download progress. Deploy.

### Browser phase 1 results (export and quantize)

- The graph (`sonify/onnx_model.py`, `StepModel`): Qwen3's forward step,
  unbatched, for Q new tokens on top of a KV cache of P (one `[8, P, 128]`
  key and value input per layer, `present_*` outputs). Attention is
  explicit (matmul, causal `where`, softmax), and the per-layer summaries
  `capture._features` computes (reach, reach max, far, entropy, sink, peak,
  update norms with and without the massive dims) are computed inside, so
  the outputs per token are logp `[V]`, nine `[28]` arrays and three `[1024]`
  vectors (pre/post-norm residual and the normalized mid-layer one, for
  drift). Linear weights are stored transposed so each projection is
  `MatMul(x, W)` with W an initializer, the form the quantizer looks for.
  Massive dims (2, 13, 35, 277), far_tokens (24) and the drift layer (19)
  are baked in and recorded in `onnx/<model>.json`.
- `torch.onnx.export(dynamo=True)`, Q dynamic 1-8192 and P 0-8192, opset 20
  (q4: 21, for its int4 embedding): 25-30 s, 3.0 GB fp32.
- `Capturer` now runs one forward step through `_step()`, so
  `OnnxCapturer` only swaps the step: traces, calibration, rendering and
  live mode work unchanged with `--onnx`. Its traces say
  `"variant": "onnx-q8"` and are normalized against
  `calibration/<model>.onnx-q8.*`. The refactored PyTorch capture
  reproduces the saved example traces field for field, and the readout and
  ambient renders of the six examples are byte-identical.
- Checks against the PyTorch capture (prefill + 4 cached steps):
  `StepModel` in torch 6.2e-6 worst relative error; the fp32 export in
  onnxruntime 3.4e-6, attn_peak identical.
- Quantization: weight-only, round to nearest, asymmetric, blocks along the
  input dim (ORT `MatMulNBits`); activations stay fp32. The embedding is
  tied to the output layer, so with an 8-bit output layer it reads that
  layer's rows (Gather + Cast + Sub + Mul + Reshape on the same
  initializers; 0.6% RMS from the fp32 table) and needs no table of its own
  (without that, q8 was 1.3 GB).
  With a 4-bit output layer it gets its own 4-bit `GatherBlockQuantized`.

| Layout | Size | KL | Top-1 | Control error | attn_peak same |
|---|---:|---:|---:|---:|---:|
| all 4-bit (blocks of 32) | 484 MB | 0.102 | 0.89 | 0.046 | 62% |
| 8-bit output layer, rest 4-bit | 462 MB | 0.091 | 0.90 | 0.046 | 62% |
| ... + 8-bit q, k | 507 MB | 0.079 | 0.90 | 0.043 | 66% |
| ... + 8-bit v, down | 523 MB | 0.053 | 0.92 | 0.037 | 68% |
| ... + 8-bit first and last 4 layers | 527 MB | 0.065 | 0.92 | 0.038 | 72% |
| ... + 8-bit attention (q, k, v, o) | 553 MB | 0.050 | 0.92 | 0.033 | 71% |
| 8-bit output layer, rest 4-bit HQQ | 462 MB | 0.077 | 0.89 | 0.041 | 64% |
| all 8-bit, blocks of 32 | 692 MB | 0.0004 | 0.99 | 0.003 | 97% |
| **all 8-bit, blocks of 128** | **622 MB** | 0.001 | 1.00 | 0.004 | 96% |

  Teacher-forced on the six examples' tokens. KL(PyTorch || graph) in
  nats and top-1 agreement over the generated tokens; control error is the
  mean |difference| of the ten main controls in [0, 1], both against
  PyTorch's calibration. 4-bit anywhere in the layers costs about in
  proportion to how much is 4-bit; no layout gets near 8-bit. Chosen:
  **q8, all 8-bit, blocks of 128, 622 MB**. q4 stays for comparison.
- The chosen and the 4-bit graph, end to end (`python -m sonify.onnx_compare`,
  `examples/onnx-q*/compare.md`): the ambient columns render both traces
  and compare what the engine plays on each generated token.

| | Top-1 | KL | Controls | Melody note same | Chord same | Quotes kept | Greedy text |
|---|---:|---:|---:|---:|---:|---:|---|
| q8 | 0.995 | 0.0008 | 0.004 | 99.5% | 100% | 91 of 96 | same in 4 of 6; `madeup` differs at token 0 (a near-tie), `recall` at 47 |
| q4 | 0.885 | 0.102 | 0.046 | 86% | 82% | 52 of 96 | differs within 6 tokens in 4 of 6; French doesn't translate (repeats the English) |

- Calibration: `sonify calibrate --onnx q8` (7.5 min; q4 1.8 min, PyTorch
  2 min) gives each graph its own. Against its own, q8's control error is
  0.011 rather than 0.004 (notes 98%, chords 99.5%) and q4's 0.047 (no
  better). The calibration's sampled continuations drift apart at
  near-ties, so a second calibration of the same model differs by about
  that much on its own. So the graphs use PyTorch's calibration
  (`[model].onnx_calibration = "pytorch"`, the default): the browser ships
  the calibration the sound was tuned against. "own" is still there.
- CPU speed in Python onnxruntime (M3 Pro, with all the features): fp32
  22 tokens/s, q4 33, q8 4.2. The 8-bit MatMulNBits kernel at fp32
  accuracy is slow on the CPU; the browser runs other kernels (phase 2).
  Whether onnxruntime-web's WebGPU MatMulNBits takes 8 bits is the first
  thing phase 2 checks.
- Live from the graph (`sonify "The capital of France is" --live --onnx q8
  --style ambient --out`, Scarlett): 16 tokens in 2.6 s, audio load mean
  26% max 44%, 0 underflows. The recording equals `sonify render --timing
  played` within 1 LSB except the last 0.1 s, where the offline render ends
  sooner; the PyTorch path does the same.
- The PyTorch path is untouched: the six examples re-render byte-identical
  in both styles.
- Gotchas:
  - `self.embed[ids]` exports as GatherND, which the quantizer skips (the
    first q4 was 1.0 GB with an fp32 embedding). `F.embedding` exports as
    Gather.
  - `MatMulNBitsQuantizer(nodes_to_include=...)` adds nodes to the op-type
    match instead of restricting it, so the first "mixed" layouts were all
    8-bit. Pass `nodes_to_exclude` (every other node) instead.
  - The quantizer's Gather path is 4-bit only; an 8-bit embedding needs the
    sharing above (or its own dequantize).
  - `torch.onnx.export` with `forward(input_ids, *past)`: `dynamic_shapes`
    must nest the same way, `({0: Q}, ({1: P}, ...))`.
  - Greedy text is fragile at near-ties: even q8 changes `madeup`'s first
    token. The browser's GPU arithmetic will do the same now and then, so
    a visitor's text can differ from a local run on the same prompt.
- User, after browser phase 1: 622 MB is acceptable; by ear the 8-bit
  renders sound the same as the PyTorch ones.

### Browser phase 2 results (inference in the browser)

- `web/`: `bench.html` + `js/bench.js` (a developer page: load, run, tokens
  coloured by entropy, timings; `window.bench` is the scripted API),
  `js/engine.js` (module worker: onnxruntime-web 1.31.1 and tokenizers.js
  0.2.0 from jsDelivr, pinned; the token loop) and `js/capture.js` (the
  records: a port of `Capturer.run` / `_record` / `_ctx_step`, same
  fields). `sonify web` builds `web/model/` (manifest from the export's
  JSON and mapping.toml, tokenizer files, a link to the q8 graph; not in
  git) and serves `web/` with COOP/COEP headers (cross-origin isolation, so
  WASM gets threads).
- WebGPU keeps the KV cache on the GPU between steps
  (`preferredOutputLocation: "gpu-buffer"` for the `present_*` outputs, fed
  back as the next `past_*`); only the features come back (logp is 600 KB
  a token).
- The check (`python -m sonify.web_check`, headless Chrome 158 through
  Playwright, `examples/web-q8/check.md`): the six examples, 64 tokens,
  against Python's onnxruntime running the same graph.
  - Both WebGPU and WASM give the same 64-token greedy text as Python on all
    six.
  - On the same tokens: controls within 3.3e-5 (mean 1e-5), entropy within
    6.4e-5 nats, attn_peak and the top-6 lists identical, and the ambient
    engine plays the same notes, chords and quotes.
  - Tokenizer: 37 of 37 texts give the same ids, decode and per-token decode
    as transformers (whitespace, accents, combining marks, full-width, CJK,
    Arabic, emoji with ZWJ, flags, code, numbers, chat special tokens, a
    300-character run, the empty string, the calibration prompts, the
    examples).
  - Stop: a stop message ends a run within 45 ms (`stop_reason "stopped"`).

| M3 Pro, Chrome 158 | Session start | Prefill | Step | Tokens/s |
|---|---:|---:|---:|---:|
| WebGPU | 1.8-2.8 s | 0.06-0.44 s (4-99 prompt tokens) | 44-46 ms | 20-22 |
| WASM, 4 threads | 1.0-1.2 s | 0.22-0.88 s | 185-191 ms | 5.1-5.3 |

  A 448-token WebGPU run goes from 48 ms to 53 ms a step. Both are well
  above ambient's 2 tokens/s; WASM is just above the readout's 4. The first
  run on WebGPU compiles its kernels (about 1 s more); the page should warm
  up once after loading. Downloads here are from localhost (0.3-0.5 s);
  over the network, 622 MB is the wait.
- Gotchas:
  - A module worker resolves relative URLs against its own script
    (`js/`), not the page: pass absolute URLs in.
  - tokenizers.js `decode([])` throws; an empty prompt must be refused
    before the model.
  - WebGPU needs a secure context: headless Chrome has it on `localhost`
    (Metal 3, shader-f16, subgroups), not on `about:blank`.
  - onnxruntime-web logs a warning that some nodes aren't on WebGPU: the
    shape ops, which it puts on the CPU on purpose. The step time shows the
    8-bit MatMulNBits run on the GPU (45 ms vs 187 ms on WASM).
  - For phase 4: WASM threads need cross-origin isolation, and GitHub Pages
    can't set headers (a service worker such as coi-serviceworker can;
    otherwise WASM runs single-threaded, slower, not measured yet).
- User, after browser phase 2: glad the WASM backend keeps up.

### Browser phase 3 results (the sound in JavaScript)

- `web/js/sound/`: `dsp.js` (helpers, PingPong, FDNReverb, Limiter, noise),
  `readout.js` (synth.py's ChordVoices, Drones, Engine), `ambient.js`
  (Key, Harmony, Mallets, Pad, AmbientEngine), `phrasing.js`,
  `features.js` (pre_signals, Normalizer, token_onsets, ControlTrack),
  `player.js` (Player, render_trace), `processor.js` (the AudioWorklet:
  the Player on the audio thread, 256-sample engine blocks handed out 128
  frames at a time) and `client.js` (main thread: normalize, schedule,
  play). Pure ES modules, so the same code runs in Node for the checks.
  A line-by-line port in float64 that keeps numpy's operation order where
  it matters: `linspace` as `i * step + start`, numpy's pairwise summation
  for sums and means (checked against np.sum: 300 of 300 at every length),
  `array ** 2` as `x * x`, scipy's lfilter recursion.
- `sonify web` also writes `web/model/sound.json` (1.1 MB): both styles'
  merged config, the layer bands, the calibration reduced to what the
  Normalizer reads (per-layer median/IQR, the reach trend, each
  pre-signal's sorted calibration values), numpy's noise for the 16 accent
  clicks, and the limiter's initial filter state (scipy's lfilter_zi).
- Randomness: the readout's hiss comes from numpy's generator, which the
  browser can't reproduce; it uses its own (xoshiro128** + Box-Muller),
  statistically the same. The check feeds numpy's stream to the JS engine
  instead, so the comparison covers everything. The ambient engine has no
  randomness. Python is unchanged.
- The check (`python -m sonify.sound_check`, `examples/web-q8/sound.md`),
  the six example traces in both styles:
  - JS (Node) vs `synth.render_trace`: max |difference| 5e-13 to 1.1e-12
    (readout) and 7e-16 to 1.9e-14 (ambient), no 16-bit sample differs, the
    normalized controls are bit-identical and every note event is the same.
  - Through the AudioWorklet in headless Chrome (OfflineAudioContext) vs
    the Node render: within float32 rounding (max 3e-8). Ambient: 5 of 6
    exactly the float32 rounding of the Node render, one with 8 samples a
    float32 step away; readout 26-103 samples (of ~2M) a step away: V8's
    maths functions differ slightly between Node 22 (V8 12.4) and Chrome
    158. Because the browser's output is float32, 126-348 samples per render
    land one 16-bit step away from the float64 render.
  - Speed: Node 4-4.5x real time (readout), 7.4-7.9x (ambient); in Chrome's
    worklet 5.6-6.4x and 8.5-9.2x, so the audio thread needs ~11-18% of a
    core.
- The bench page has Play (ambient or readout) and Silence: the last run,
  scheduled as `sonify render` would (clock pace) and played live by the
  worklet, with the sounding token highlighted. Headless Chrome: both
  styles start, played events arrive in time, no errors.
- To watch in phase 4: the engines allocate their block buffers each
  block (garbage on the audio thread); the ambient worklet precomputes its
  20 chime waves at start (~54 MB, under a second).
- User, after browser phase 3: both styles in bench.html sound good.

### Browser phase 4 design (the site)

- `web/index.html` + `js/site.js`, one page: load the model (download
  progress, then "stored in your browser"), a prompt box, the six contrast
  prompts as one-click examples, the style (ambient or readout), the length,
  Play and Stop. The text appears as it is heard, as live mode prints it:
  colour = entropy, bold = surprisal accent, underline = recall (reach >
  0.8), the prompt dim during the sweep. A short "what you hear" per style.
- Live scheduling is `Live.play`'s, moved into the worklet (processor.js):
  the main thread sends each record with its controls, the worklet gives it
  a time from its own clock (`pl.t + lead`, the prompt sweep, then the
  clock pace with rests; if generation falls behind, the clock waits) and
  calls the same Player. Python reads `pl.t` from another thread; the
  worklet reads it between blocks, so it is exact. Each played token comes
  back with the AudioContext time its block starts, and the page shows it
  when `getOutputTimestamp()` says it is being heard.
- The model is stored with the Cache API the first time (the download is
  streamed into the cache and into memory at once), so a second visit loads
  from disk. "Forget the model" deletes it.
- Backend: WebGPU when the browser has it, else WASM; if a WebGPU session
  fails to build, WASM. A two-token warm-up after loading compiles the
  WebGPU kernels, as `sonify live` warms up.
- GC on the audio thread: measured instead of rewritten. A 52 s ambient and
  a 21 s readout render in Node with `--trace-gc`: 20 scavenges a second
  (readout), median 0.04-0.08 ms, max 0.7 ms (at start), two small
  mark-compacts (≤3.7 ms, at load). One 128-frame quantum is 2.7 ms, so
  the per-block buffers stay; the engines are unchanged and stay checked
  sample for sample against Python.
- A trace of each run (JSONL, `t_play` on the played records, as
  `out/live/`) can be downloaded, so `sonify render x.jsonl --timing played`
  re-renders what the browser played.
- `sonify site` writes the deployable copy (no bench, no tests; the
  manifest points at the weights' URL).

### Browser phase 4 results (the site)

- `web/index.html` + `js/site.js`; processor.js gained the live scheduler
  (`prompt`, `header`, `rec`, `end`, `halt`, `dispose`) and the context
  time of each played block; engine.js gained the Cache API, the auto
  backend (WebGPU, else WASM; WASM if the WebGPU session fails), a warm-up
  and the prompt's first two tokens as text. The bench still works
  (`web_check` and `sound_check` give the same numbers as in phases 2-3).
- The check (`python -m sonify.site_check`, headless Chrome through
  `window.site`, `examples/web-q8/site.md`): the six examples, 24 tokens,
  in both styles, played live.
  - Every token plays at its offline clock time: the browser's `t_play`
    against `features.token_onsets`, relative to the first token, within
    3e-13 s (float rounding).
  - Each sound starts in the block of its slot: the AudioContext time of
    the block against the slot, within 2.7-4.0 ms (one block is 5.3 ms).
  - The worklet plays what Python's `render_trace(mode="played")` of the
    same trace plays, on every token (notes, levels, chords, quotes): live
    in the browser = `sonify render --timing played`.
  - Every played token is shown, in order. Stop 6 s into a 256-token
    answer: 100 of 200 generated records played, none scheduled after the
    release, the run over 0.1 s later. Console clean.
- Loading: first visit 4.3 s on localhost (download 2.0 s, session 1.5 s,
  warm-up 0.3 s); a second visit reads the model from the Cache API (0.3 s)
  and is ready in 2.4 s. Chrome's incognito-like default profile refuses
  to store 622 MB (`cache.put` fails, the page goes on without storing);
  a normal profile stores it.
- Backends: WebGPU ~22 tokens/s with or without cross-origin isolation.
  WASM with isolation, 4 threads: 3-5.5 tokens/s (3.1 while the Mac was
  busy), about the readout's 4; without isolation, one thread: 1.3
  tokens/s, below ambient's 2. So the host has to send COOP/COEP.
- The model's URL is the Cache API key, so each graph gets its own URL:
  locally `?v=<size>-<mtime>`, deployed pinned to the Hugging Face commit
  (or `?v=<sha256>` when the graph is copied into the site).
- Hosting (user's choice, 2026-12-02, after first picking a Hugging Face
  Space): the graph on Hugging Face, the site on Cloudflare Pages at
  https://sonify.mattdeeds.com (mattdeeds.com is a zone in the user's
  Cloudflare account). `python -m sonify.deploy` puts the graph in the
  model repo `mdeeds/llm-sonify-qwen3-0.6b-onnx` (model card, Qwen's
  LICENSE; skipped if the sha256 there matches), builds the site pinned to
  the commit that last changed the graph, and runs `wrangler pages deploy`
  to the Pages project `llm-sonify` (llm-sonify.pages.dev). `_headers`
  gives the isolation. The custom domain was set up once through the API:
  adding it to the project created no DNS record, so a proxied CNAME
  `sonify -> llm-sonify.pages.dev` was added by hand. (A Space page shows
  the site in a non-isolated iframe; the page still links to itself when
  framed.)
- Tested before deploying: the built site on one origin, the graph on
  another with CORS (as huggingface.co serves it): isolated, fetched
  cross-origin under COEP, stored, and read from the cache on the next
  visit.
- Deployed 2026-12-02 (graph at commit 4e2795d of the model repo).
  huggingface.co redirects to its Xet CDN; both send CORS. The live site in
  headless Chrome: cross-origin isolated, WebGPU, 622 MB from Hugging Face
  in 11.8 s (ready in 17 s), stored; ambient/recall and readout/french
  played with every token on its slot and the same notes as Python's
  render; a second visit read the cache (ready 2.7 s) and ran WASM on 4
  threads at 4.7 tokens/s. Console clean.
- Fixed after deploying (user: Load started faint music): a fresh engine
  already plays its bed (ambient pad, readout drones; -25 dB peak, no
  tokens needed), and the worklet started rendering at the Load click. The
  worklet now sleeps (outputs zeros, its clock stopped) until a prompt or
  Play, fades in over 0.15 s as live.py's stream does, and after a final
  release + tail_s fades out over 1 s and sleeps again. Measured on the
  live site with an AnalyserNode: silent after Load, -29/-22 dB RMS
  playing (ambient/readout), silent tail_s + 2.5 s after. With a schedule
  (the offline checks) the worklet renders at once at unity gain and
  never sleeps.
- The engines' end fade came after the reverb send (Python and JS): the
  pad (ambient) and the drones (readout) went on feeding the reverb after
  the final release, a wash that never stopped (ambient -40 dB peak,
  readout -56 dB; `sonify live` played it between prompts). Fixed in both
  engines, with the user's go-ahead (2026-12-02): the fade now comes before
  the sends. The six examples in both styles are sample-identical up to
  the release and differ from ~36 ms after it; the tails now decay
  (ambient's last tail second -40 to -46 dB peak, was -25 to -37; an idle
  engine is at -56 dB 10 s after a release, -91 dB at 20 s). Summaries
  re-rendered from the saved traces: whole-render RMS moves by <= 0.01 dB.
  JS still matches Python (`sound_check`: same max differences, no 16-bit
  sample differs).
- Follow-ups after deploying (user, 2026-12-02):
  - "I still hear the pads start up when clicking load the model": not the
    code (silent on a fresh profile, live) but the browser cache. The
    mattdeeds.com zone's Browser Cache TTL gives `.js` (not .html or .json)
    `max-age=14400`, so the user's browser kept the old processor.js for
    up to 4 hours (pages.dev sends max-age=0). Fix without touching the
    zone: `build_site` puts the scripts in `js-<12 hex of their sha256>/`
    and rewrites index.html's one script tag; `_headers` makes `/js-*`
    immutable for a year (the page itself stays max-age=0). Checked live:
    index.html revalidates and points at the new directory.
  - Restyled after docs/infographic.html (the user's favourite): its fonts
    (Bricolage Grotesque, Instrument Sans, JetBrains Mono; self-hosted in
    web/fonts/, OFL, since the page is cross-origin isolated), palette,
    five-colour entropy ramp, panels. "What you hear" and "About" became:
    the score (web/js/score.js: the last 16 tokens heard, drawn live from
    each token's controls and the notes the engine played; before the
    first Play, the first 16 tokens of confident.jsonl as the JS engines
    play them, web/js/score-example.js), the patch (the six measurements
    and the chosen style's sounds) and the path plus the two clocks (from
    the style's playback settings and the chosen length). Text kept short.
  - MIDI out (web/js/midi.js): the engine's played notes, each message
    stamped with the performance.now() time its sound is heard (the
    worklet's block time mapped through getOutputTimestamp). Channels:
    1 melody (ambient word notes held to the next, light notes for their
    hold), 2 the other guesses, 3 surprise, 4 recall (at its delay), 5 the
    pad (held, changed with the chord), or all on 1; per token CC1 unsure,
    CC16-19 bands, CC20 drift, CC91 reach. Velocity from the engine level
    (melody -24..-10 dB, guesses -60..-20 dB, below -60 dB not sent).
    The built-in sound goes through a GainNode that can be muted.
    site_check drives it through a stand-in port (examples/web-q8/site.md,
    "MIDI out"): every melody note found, its timestamp within one frame
    before the text shows (median 7-8 ms, max 17 ms), every message sent
    57+ ms ahead (none late), no stuck notes, in both styles and on one
    channel. Not tried with a real synth yet.
  - Then (user): the spec strip under the lede took too much room, so the
    model is named in the lede instead; MIDI out got a "?" whose tooltip
    (hover or tap) lists the channels and CCs, instead of a line of text.
  - Footer: mattdeeds.com, the model on Hugging Face, and the source on
    GitHub once it has its own repo (deploy.py's REPO_URL, None for now).
  - 2026-12-03 (user): the patch was too sparse on what is measured. Each
    measurement now has a technical line (the quantity, where in the
    model, how it is reduced: entropy over 151,936 tokens; top 6;
    surprisal; ‖Δh‖ without the 4 massive dims, per-layer median/IQR,
    bands of 7; max-head attention distance without the sink, detrended,
    layers 15-28; drift_ctx after layer 19 vs an EMA of 0.9). Above the
    rows, a diagram of the taps (drawTaps) over one real step (" is" ->
    " Paris", examples/onnx-q8/confident.jsonl): the 28 layer update
    sizes (log scale), the reach bracket, the drift tap, the top 6 with
    entropy and surprisal. "Measure" and "Rank" in the path say more.
  - Settings (user's idea, instead of listing each sound's parameters):
    web/js/tune.js, at the bottom of the page. Per style, 2-5 parameters
    per mapping (paths into the style's config: thresholds, levels,
    attacks, echo, key and mode, chord pace), sliders and selects with
    a reset each and Reset all. Edits stay in the tab; the run's config
    is a copy with them applied (tunedCfg), the Normalizer and the score
    use it, and ensureSound builds the style's engine again from it when
    the edits differ from the ones it was built with (the old node rings
    out its tail first). delay_max_ms is kept >= delay_min_ms (the delay
    line is sized from it). The readout's pluck clicks are numpy noise
    shipped for the default chord's notes only; a note only the settings
    reach (another lowest note or octave count) now gets JS noise from the
    same seed instead of throwing (a throw in the worklet's constructor
    left Play waiting for "ready"; SoundOut.create now rejects on
    processorerror). Checked: every setting at its min and max (each key
    and mode) renders two real traces in Node, finite and within full
    scale (204 renders); in Chrome an edited key moves the melody, Reset
    all gives back the default notes exactly, console clean; sound_check
    unchanged (readout still matches Python to 1e-12).
- Not done: tokens that are part of a UTF-8 character (CJK, emoji) show as
  U+FFFD, as live mode prints them (the record's text is per token).

## Phases

1. Environment + plan. Done 2026-11-20.
2. Capture + per-token table + sanity checks. Done 2026-11-21.
3. Calibration and normalization. Done 2026-11-21.
4. Offline render of the contrast prompts, plots, listening notes. Done 2026-11-21.
5. Live mode (sounddevice + OSC). Done 2026-11-23.
6. Stretch, only when asked: SAE feature motifs; weights as wavetables.
7. Ambient style, in four phases (above). Done 2026-11-24.
8. Browser version, in four phases (above). Phases 1-3 done 2026-11-25 (q8; the model in the browser; the sound in JS); phase 4 (the site) done 2026-12-02, live at https://sonify.mattdeeds.com (Cloudflare Pages; the model on Hugging Face).
