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
| Location | `nursery/audio/experiments/llm-sonify`, no repo of its own | The two-tier rule for young projects |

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

## Phases

1. Environment + plan. Done 2026-11-20.
2. Capture + per-token table + sanity checks. Done 2026-11-21.
3. Calibration and normalization. Done 2026-11-21.
4. Offline render of the contrast prompts, plots, listening notes. Done 2026-11-21.
5. Live mode (sounddevice + OSC). Done 2026-11-23.
6. Stretch, only when asked: SAE feature motifs; weights as wavetables.
7. Ambient style, in four phases (above). Done 2026-11-24.
