# JS sound engines vs Python (synth.render_trace)

Six example traces, both styles; the JS readout is fed numpy's noise stream. max |diff| is over the float output; 16-bit = samples whose 16-bit value differs; controls = worst |difference| of the normalized controls; played = the engine's note events identical (to 1e-9).

| style | example | seconds | max \|diff\| | 16-bit | controls | played | JS speed |
|---|---|---:|---:|---:|---:|---|---:|
| readout | confident | 21.5 | 5.9e-13 (-245 dBFS) | 0 of 2064384 | 0.0e+00 | same (67) | 4.4x realtime |
| readout | madeup | 21.5 | 8.1e-13 (-242 dBFS) | 0 of 2064384 | 0.0e+00 | same (80) | 4.0x realtime |
| readout | recall | 21.5 | 1.1e-12 (-240 dBFS) | 0 of 2064384 | 0.0e+00 | same (161) | 4.0x realtime |
| readout | code | 21.5 | 6.6e-13 (-244 dBFS) | 0 of 2064384 | 0.0e+00 | same (66) | 4.5x realtime |
| readout | french | 21.5 | 5.2e-13 (-246 dBFS) | 0 of 2064384 | 0.0e+00 | same (80) | 4.4x realtime |
| readout | loop | 21.5 | 6.1e-13 (-244 dBFS) | 0 of 2064384 | 0.0e+00 | same (90) | 4.5x realtime |
| ambient | confident | 53.0 | 1.9e-14 (-274 dBFS) | 0 of 5088256 | 0.0e+00 | same (67) | 7.9x realtime |
| ambient | madeup | 57.5 | 6.9e-16 (-303 dBFS) | 0 of 5520384 | 0.0e+00 | same (80) | 7.7x realtime |
| ambient | recall | 52.0 | 7.5e-16 (-303 dBFS) | 0 of 4992000 | 0.0e+00 | same (161) | 7.4x realtime |
| ambient | code | 50.5 | 1.4e-15 (-297 dBFS) | 0 of 4848128 | 0.0e+00 | same (66) | 7.9x realtime |
| ambient | french | 51.5 | 9.3e-16 (-301 dBFS) | 0 of 4944384 | 0.0e+00 | same (80) | 7.6x realtime |
| ambient | loop | 51.5 | 7.2e-16 (-303 dBFS) | 0 of 4944384 | 0.0e+00 | same (90) | 7.8x realtime |

## Through the AudioWorklet (headless Chrome, OfflineAudioContext)

The same schedules rendered by web/js/sound/processor.js in Chrome's audio engine, against the JS render above (all but render_trace's final 50 ms fade). The output is float32: max |diff| is that rounding ("vs float32": against the JS render rounded to float32).

| style | example | max \|diff\| | vs float32 | not the float32 rounding | 16-bit | played | speed |
|---|---|---:|---:|---:|---:|---:|---:|
| readout | confident | 3.0e-08 | 7.5e-09 | 55 | 126 of 2059584 | 67 | 6.0x realtime |
| readout | madeup | 3.0e-08 | 1.5e-08 | 103 | 156 of 2059584 | 80 | 6.2x realtime |
| readout | recall | 3.0e-08 | 1.5e-08 | 74 | 148 of 2059584 | 161 | 5.6x realtime |
| readout | code | 3.0e-08 | 1.9e-09 | 39 | 144 of 2059584 | 66 | 6.4x realtime |
| readout | french | 3.0e-08 | 1.5e-08 | 26 | 151 of 2059584 | 80 | 6.3x realtime |
| readout | loop | 3.0e-08 | 1.5e-08 | 63 | 142 of 2059584 | 90 | 6.2x realtime |
| ambient | confident | 3.0e-08 | 1.5e-08 | 8 | 224 of 5083456 | 67 | 8.5x realtime |
| ambient | madeup | 3.0e-08 | 0.0e+00 | 0 | 348 of 5515584 | 80 | 8.8x realtime |
| ambient | recall | 3.0e-08 | 0.0e+00 | 0 | 258 of 4987200 | 161 | 8.6x realtime |
| ambient | code | 3.0e-08 | 0.0e+00 | 0 | 248 of 4843328 | 66 | 9.2x realtime |
| ambient | french | 2.9e-08 | 0.0e+00 | 0 | 256 of 4939584 | 80 | 8.8x realtime |
| ambient | loop | 2.8e-08 | 0.0e+00 | 0 | 256 of 4939584 | 90 | 9.0x realtime |
