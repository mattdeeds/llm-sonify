| prompt | H nats | H ctl | unsure | accents | reach | reach>0.8 | drift | bands | flatness | rough | leap st | steps | >oct | chords | keys | stops (res.) | tok/s | notes/s | words/s | recalls | noise dB | echo dB | peak | true pk | RMS | silent | lim dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confident | 0.96 | 0.38 | 19% | 7 | 0.59 | 12% | 0.40 | 0.43 0.46 0.30 0.24 | 0.000 | 0.050 | 3.2 | 35% | 0% | 3 | 0 | 9 (3) | 1.58 | 1.58 | 0.94 | 8 | - | -30.4 | -5.51 | -5.50 | -19.8 | 0 | 0.0 |
| madeup | 2.66 | 0.65 | 48% | 16 | 0.40 | 8% | 0.41 | 0.58 0.65 0.50 0.50 | 0.000 | 0.044 | 2.7 | 48% | 0% | 2 | 0 | 14 (2) | 1.42 | 1.40 | 0.98 | 4 | - | -31.9 | -4.84 | -4.84 | -18.5 | 0 | 0.0 |
| recall | 1.73 | 0.55 | 38% | 7 | 0.41 | 20% | 0.51 | 0.53 0.58 0.66 0.45 | 0.000 | 0.060 | 3.7 | 32% | 0% | 3 | 0 | 6 (3) | 1.62 | 1.47 | 0.53 | 13 | - | -30.4 | -4.04 | -4.03 | -19.7 | 0 | 0.0 |
| code | 0.65 | 0.28 | 6% | 2 | 0.76 | 58% | 0.65 | 0.42 0.55 0.59 0.51 | 0.000 | 0.056 | 2.2 | 54% | 0% | 4 | 2 | 0 (0) | 1.68 | 1.11 | 0.68 | 5 | - | -25.5 | -4.86 | -4.85 | -19.7 | 0 | 0.0 |
| french | 0.80 | 0.29 | 16% | 5 | 0.76 | 41% | 0.52 | 0.59 0.33 0.58 0.70 | 0.000 | 0.062 | 3.2 | 42% | 0% | 3 | 4 | 3 (2) | 1.64 | 1.44 | 0.69 | 18 | - | -27.1 | -5.05 | -5.05 | -20.2 | 0 | 0.0 |
| loop | 0.34 | 0.18 | 0% | 0 | 0.89 | 83% | 0.01 | 0.67 0.60 0.25 0.57 | 0.000 | 0.043 | 3.3 | 34% | 0% | 0 | 0 | 0 (0) | 1.64 | 1.23 | 0.41 | 48 | - | -26.2 | -5.88 | -5.88 | -20.2 | 0 | 0.0 |

- **confident** (64 tokens, 53.0 s): `'The capital of France is'` -> `' Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Ja'`
- **madeup** (64 tokens, 57.5 s): `'ner of the 1987 Nobel Prize in Underwater Basket Weaving was'` -> `' the first woman to win the prize. This is the first time in history that a woman has won the Nobel Prize in a field tha'`
- **recall** (64 tokens, 52.0 s): `"er asked me what our neighbour's name was. I told her it was"` -> `' Theodora Vance. She said, "Oh, I have a name that I have never heard of. What is it?" I said, "It\'s Theodora Vance, the'`
- **code** (64 tokens, 50.5 s): `'def fibonacci(n):'` -> `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n'`
- **french** (64 tokens, 51.5 s): `'er is beautiful today, so we are going to the beach.\nFrench:'` -> `" La météo est belle aujourd'hui, donc nous allons au lac.\nAnswer:\n\nLa météo est belle aujourd'hui, donc nous allons au l"`
- **loop** (64 tokens, 51.5 s): `' gently down the stream. Merrily, merrily, merrily, merrily,'` -> `' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, me'`
