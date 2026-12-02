# The site in headless Chrome (web/index.html)

`python -m sonify.site_check`, 24 tokens per prompt, played live through `window.site`.

## Live

slots: worst difference between the browser's playback times and `features.token_onsets` (clock), relative to the first token. starts: worst difference between when each token's block starts (AudioContext time) and its slot, relative to the first; under one engine block (5.33 ms) means each sounds in the block of its slot. engine: tokens where the worklet played the same thing (notes, levels, chords, quotes) as Python's `render_trace(mode="played")` of the same trace.

| style / prompt | played | shown | in order | slots | starts | engine | wall | text |
|---|---:|---:|---|---:|---:|---:|---:|---|
| ambient/confident | 27/27 | 27 | yes | 0e+00 s | 2.67 ms | 27/27 | 20.4 s | " Paris. The capital of Italy is Rome. Th" |
| ambient/madeup | 40/40 | 40 | yes | 4e-15 s | 4.00 ms | 40/40 | 18.0 s | " a woman named Lillian. She was the firs" |
| ambient/recall | 121/121 | 121 | yes | 3e-13 s | 3.99 ms | 121/121 | 20.1 s | " Theodora Vance. She said, \"Oh, I have a" |
| ambient/code | 26/26 | 26 | yes | 0e+00 s | 2.67 ms | 26/26 | 18.5 s | "\n    if n == 0:\n        return 0\n    eli" |
| ambient/french | 40/40 | 40 | yes | 0e+00 s | 3.83 ms | 40/40 | 19.1 s | " La météo est belle aujourd'hui, donc no" |
| ambient/loop | 50/50 | 50 | yes | 7e-14 s | 4.00 ms | 50/50 | 19.0 s | " merrily, merrily, merrily, merrily, mer" |
| readout/confident | 27/27 | 27 | yes | 4e-16 s | 4.00 ms | 27/27 | 9.0 s | " Paris. The capital of Italy is Rome. Th" |
| readout/madeup | 40/40 | 40 | yes | 2e-15 s | 4.00 ms | 40/40 | 9.1 s | " a woman named Lillian. She was the firs" |
| readout/recall | 121/121 | 121 | yes | 7e-15 s | 4.00 ms | 121/121 | 9.5 s | " Theodora Vance. She said, \"Oh, I have a" |
| readout/code | 26/26 | 26 | yes | 0e+00 s | 3.33 ms | 26/26 | 9.0 s | "\n    if n == 0:\n        return 0\n    eli" |
| readout/french | 40/40 | 40 | yes | 0e+00 s | 3.67 ms | 40/40 | 9.0 s | " La météo est belle aujourd'hui, donc no" |
| readout/loop | 50/50 | 50 | yes | 9e-14 s | 3.90 ms | 50/50 | 9.2 s | " merrily, merrily, merrily, merrily, mer" |

## Stop, cache, backends

- Stop 6 s into a 256-token ambient answer: halted True, stop reason `stopped`, 100 of 184 records played and 100 shown, 0 with a playback time after the release; the run ended 0.1 s after Stop (release, then heard). Status after: "Stopped.".
- First visit: button "Load the model (622 MB download)"; webgpu, model from network, stored True, ready in 7.1 s (localhost download 3.6 s, session 2.7 s, warm-up 0.4 s).
- Second visit: button "Load the model"; model from cache, ready in 2.8 s (read 0.3 s).
- WASM, cross-origin isolated (wasm): 4 threads, 4.6 tokens/s.
- WASM, not isolated (no COOP/COEP headers; wasm): 1 thread, 1.2 tokens/s; a 99-token prompt prefills in 3.4 s.
- WebGPU, not isolated: webgpu, 19.3 tokens/s.

## Console

- first: clean
- second: clean
- open: clean
