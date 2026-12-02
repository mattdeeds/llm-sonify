# Browser vs Python onnxruntime (q8 graph)

Teacher-forced on Python's tokens: controls = mean |difference| of the ten main controls in [0, 1] (PyTorch's calibration); entropy = worst |difference| in nats; peak / top-k = share of attn_peak values / top-6 lists that match; note / chord / quotes = what the ambient engine plays. Text: first generated token that differs from Python's greedy run (- = same 64 tokens).

## webgpu

Download 0.5 s (localhost), session 2.5 s, onnxruntime-web 1.31.1, 4 WASM threads, cross-origin isolated True.

| example | text | controls | entropy | peak | top-k | note | chord | quotes | prefill | step | tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confident | - | 0.0000 | 5.1e-05 | 100.0% | 100% | 100% | 100% | 8/8 | 55 ms (5) | 44 ms | 22.6 |
| madeup | - | 0.0000 | 5.0e-05 | 100.0% | 100% | 100% | 100% | 10/10 | 113 ms (18) | 44 ms | 21.3 |
| recall | - | 0.0000 | 5.5e-05 | 100.0% | 100% | 100% | 100% | 13/13 | 432 ms (99) | 43 ms | 22.3 |
| code | - | 0.0000 | 4.7e-05 | 100.0% | 100% | 100% | 100% | 5/5 | 76 ms (4) | 44 ms | 21.8 |
| french | - | 0.0000 | 5.3e-05 | 100.0% | 100% | 100% | 100% | 17/17 | 111 ms (18) | 44 ms | 22.1 |
| loop | - | 0.0000 | 5.5e-05 | 100.0% | 100% | 100% | 100% | 47/47 | 142 ms (28) | 44 ms | 21.4 |

## wasm

Download 0.3 s (localhost), session 1.0 s, onnxruntime-web 1.31.1, 4 WASM threads, cross-origin isolated True.

| example | text | controls | entropy | peak | top-k | note | chord | quotes | prefill | step | tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confident | - | 0.0000 | 5.0e-05 | 100.0% | 100% | 100% | 100% | 8/8 | 218 ms (5) | 182 ms | 5.5 |
| madeup | - | 0.0000 | 6.4e-05 | 100.0% | 100% | 100% | 100% | 10/10 | 308 ms (18) | 178 ms | 5.5 |
| recall | - | 0.0000 | 5.9e-05 | 100.0% | 100% | 100% | 100% | 13/13 | 883 ms (99) | 181 ms | 5.4 |
| code | - | 0.0000 | 4.8e-05 | 100.0% | 100% | 100% | 100% | 5/5 | 200 ms (4) | 176 ms | 5.6 |
| french | - | 0.0000 | 5.9e-05 | 100.0% | 100% | 100% | 100% | 17/17 | 282 ms (18) | 176 ms | 5.6 |
| loop | - | 0.0000 | 6.2e-05 | 100.0% | 100% | 100% | 100% | 47/47 | 349 ms (28) | 177 ms | 5.4 |

## Extras (first backend)

- Tokenizer: 37 of 37 texts give the same ids, decode and per-token decode as transformers (edge cases, the 22 calibration prompts, the 6 examples).
- Long run: 448 tokens; median step 45.6 ms over the first 32, 51.7 ms over the last 32.
- Stop after 1.5 s of a 400-token run: stop reason `stopped` after 31 tokens, 12 ms after the request.

