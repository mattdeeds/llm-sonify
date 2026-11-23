| prompt | H nats | H ctl | unsure | accents | reach | reach>0.8 | drift | bands | flatness | rough | leap st | steps | >oct | chords | keys | noise dB | echo dB | peak | true pk | RMS | silent | lim dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confident | 0.96 | 0.38 | 19% | 7 | 0.59 | 12% | 0.40 | 0.43 0.46 0.30 0.24 | 0.000 | 0.055 | 3.1 | 41% | 0% | 3 | 0 | - | -28.0 | -4.86 | -4.85 | -20.0 | 0 | 0.0 |
| madeup | 2.66 | 0.65 | 48% | 16 | 0.40 | 8% | 0.41 | 0.58 0.65 0.50 0.50 | 0.000 | 0.052 | 3.5 | 40% | 0% | 3 | 0 | - | -29.4 | -3.79 | -3.78 | -19.3 | 0 | 0.0 |
| recall | 1.73 | 0.55 | 38% | 7 | 0.41 | 20% | 0.51 | 0.53 0.58 0.66 0.45 | 0.000 | 0.056 | 3.4 | 38% | 0% | 4 | 0 | - | -27.7 | -4.34 | -4.34 | -18.8 | 0 | 0.0 |
| code | 0.65 | 0.28 | 6% | 2 | 0.76 | 58% | 0.65 | 0.42 0.55 0.59 0.51 | 0.000 | 0.050 | 2.4 | 43% | 0% | 4 | 2 | - | -23.2 | -3.47 | -3.46 | -18.1 | 0 | 0.0 |
| french | 0.80 | 0.29 | 16% | 5 | 0.76 | 41% | 0.52 | 0.59 0.33 0.58 0.70 | 0.000 | 0.054 | 3.7 | 32% | 0% | 4 | 3 | - | -25.1 | -4.68 | -4.67 | -18.5 | 0 | 0.0 |
| loop | 0.34 | 0.18 | 0% | 0 | 0.89 | 83% | 0.01 | 0.67 0.60 0.25 0.57 | 0.000 | 0.038 | 3.5 | 32% | 0% | 0 | 0 | - | -24.1 | -4.74 | -4.74 | -18.0 | 0 | 0.0 |

- **confident** (64 tokens, 44.0 s): `'The capital of France is'` -> `' Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Ja'`
- **madeup** (64 tokens, 44.0 s): `'ner of the 1987 Nobel Prize in Underwater Basket Weaving was'` -> `' the first woman to win the prize. This is the first time in history that a woman has won the Nobel Prize in a field tha'`
- **recall** (64 tokens, 44.0 s): `"er asked me what our neighbour's name was. I told her it was"` -> `' Theodora Vance. She said, "Oh, I have a name that I have never heard of. What is it?" I said, "It\'s Theodora Vance, the'`
- **code** (64 tokens, 44.0 s): `'def fibonacci(n):'` -> `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n'`
- **french** (64 tokens, 44.0 s): `'er is beautiful today, so we are going to the beach.\nFrench:'` -> `" La météo est belle aujourd'hui, donc nous allons au lac.\nAnswer:\n\nLa météo est belle aujourd'hui, donc nous allons au l"`
- **loop** (64 tokens, 44.0 s): `' gently down the stream. Merrily, merrily, merrily, merrily,'` -> `' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, me'`
