# Browser vs Python onnxruntime (q8 graph)

Teacher-forced on Python's tokens: controls = mean |difference| of the ten main controls in [0, 1] (PyTorch's calibration); entropy = worst |difference| in nats; peak / top-k = share of attn_peak values / top-6 lists that match; note / chord / quotes = what the ambient engine plays. Text: first generated token that differs from Python's greedy run (- = same 64 tokens).

## webgpu

Download 0.9 s (localhost), session 1.9 s, onnxruntime-web 1.31.1, 4 WASM threads, cross-origin isolated True.

| example | text | controls | entropy | peak | top-k | note | chord | quotes | prefill | step | tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confident | - | 0.0000 | 5.1e-05 | 100.0% | 100% | 100% | 100% | 8/8 | 57 ms (5) | 46 ms | 20.1 |
| madeup | - | 0.0000 | 5.0e-05 | 100.0% | 100% | 100% | 100% | 10/10 | 115 ms (18) | 44 ms | 22.0 |
| recall | - | 0.0000 | 5.5e-05 | 100.0% | 100% | 100% | 100% | 13/13 | 437 ms (99) | 45 ms | 20.5 |
| code | - | 0.0000 | 4.7e-05 | 100.0% | 100% | 100% | 100% | 5/5 | 61 ms (4) | 44 ms | 21.7 |
| french | - | 0.0000 | 5.3e-05 | 100.0% | 100% | 100% | 100% | 17/17 | 105 ms (18) | 45 ms | 22.1 |
| loop | - | 0.0000 | 5.5e-05 | 100.0% | 100% | 100% | 100% | 47/47 | 141 ms (28) | 45 ms | 20.3 |

## wasm

Download 0.2 s (localhost), session 1.0 s, onnxruntime-web 1.31.1, 4 WASM threads, cross-origin isolated True.

| example | text | controls | entropy | peak | top-k | note | chord | quotes | prefill | step | tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confident | - | 0.0000 | 5.0e-05 | 100.0% | 100% | 100% | 100% | 8/8 | 257 ms (5) | 189 ms | 5.2 |
| madeup | - | 0.0000 | 6.4e-05 | 100.0% | 100% | 100% | 100% | 10/10 | 296 ms (18) | 186 ms | 5.3 |
| recall | - | 0.0000 | 5.9e-05 | 100.0% | 100% | 100% | 100% | 13/13 | 877 ms (99) | 191 ms | 5.1 |
| code | - | 0.0000 | 4.8e-05 | 100.0% | 100% | 100% | 100% | 5/5 | 222 ms (4) | 185 ms | 5.3 |
| french | - | 0.0000 | 5.9e-05 | 100.0% | 100% | 100% | 100% | 17/17 | 299 ms (18) | 186 ms | 5.3 |
| loop | - | 0.0000 | 6.2e-05 | 100.0% | 100% | 100% | 100% | 47/47 | 539 ms (28) | 187 ms | 5.2 |

## Extras (first backend)

- Tokenizer: 37 of 37 texts give the same ids, decode and per-token decode as transformers (edge cases, the 22 calibration prompts, the 6 examples).
- Long run: 448 tokens; median step 48.4 ms over the first 32, 53.1 ms over the last 32.
- Stop after 1.5 s of a 400-token run: stop reason `stopped` after 33 tokens, 45 ms after the request.

