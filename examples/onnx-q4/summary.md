| prompt | H nats | H ctl | unsure | accents | reach | reach>0.8 | drift | bands | flatness | rough | leap st | steps | >oct | chords | keys | stops (res.) | tok/s | notes/s | words/s | recalls | noise dB | echo dB | peak | true pk | RMS | silent | lim dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confident | 1.12 | 0.42 | 23% | 7 | 0.57 | 9% | 0.42 | 0.42 0.50 0.41 0.24 | 0.004 | 0.088 | 11.3 | 8% | 41% | - | - | - | - | - | - | - | -32.4 | -30.3 | -3.07 | -3.06 | -18.2 | 0 | 0.0 |
| madeup | 2.71 | 0.68 | 59% | 16 | 0.54 | 9% | 0.57 | 0.49 0.51 0.45 0.53 | 0.015 | 0.090 | 10.2 | 22% | 30% | - | - | - | - | - | - | - | -25.7 | -31.3 | -1.68 | -1.61 | -17.0 | 0 | 0.0 |
| recall | 1.70 | 0.56 | 34% | 6 | 0.36 | 9% | 0.33 | 0.48 0.52 0.50 0.44 | 0.006 | 0.088 | 13.1 | 27% | 41% | - | - | - | - | - | - | - | -29.9 | -30.4 | -2.19 | -2.16 | -17.6 | 0 | 0.0 |
| code | 0.42 | 0.24 | 2% | 0 | 0.75 | 58% | 0.65 | 0.50 0.64 0.60 0.53 | 0.001 | 0.086 | 13.9 | 17% | 44% | - | - | - | - | - | - | - | -41.0 | -24.6 | -2.87 | -2.86 | -17.4 | 0 | 0.0 |
| french | 0.57 | 0.28 | 6% | 1 | 0.71 | 53% | 0.39 | 0.31 0.27 0.56 0.41 | 0.002 | 0.070 | 15.1 | 13% | 59% | - | - | - | - | - | - | - | -35.6 | -25.9 | -2.01 | -1.94 | -18.1 | 0 | 0.0 |
| loop | 0.42 | 0.20 | 0% | 0 | 0.87 | 78% | 0.02 | 0.71 0.58 0.29 0.60 | 0.000 | 0.069 | 14.2 | 24% | 51% | - | - | - | - | - | - | - | -43.6 | -23.7 | -3.73 | -3.72 | -17.1 | 0 | 0.0 |

- **confident** (64 tokens, 21.5 s): `'The capital of France is'` -> `' Paris, and the capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Cape Town. The capi'`
- **madeup** (64 tokens, 21.5 s): `'ner of the 1987 Nobel Prize in Underwater Basket Weaving was'` -> `' the first to win the Nobel Prize in Underwater Basket Weaving. The Nobel Prize in Underwater Basket Weaving is a prize '`
- **recall** (64 tokens, 21.5 s): `"er asked me what our neighbour's name was. I told her it was"` -> `' Theodora Vance. She asked me, "What do you think of her?" I said, "I think she\'s a good neighbour. She\'s a good person.'`
- **code** (64 tokens, 21.5 s): `'def fibonacci(n):'` -> `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n'`
- **french** (64 tokens, 21.5 s): `'er is beautiful today, so we are going to the beach.\nFrench:'` -> `' The weather is beautiful today, so we go to the beach.\nAnswer:\n\nA. The weather is beautiful today, so we go to the beac'`
- **loop** (64 tokens, 21.5 s): `' gently down the stream. Merrily, merrily, merrily, merrily,'` -> `' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, me'`
