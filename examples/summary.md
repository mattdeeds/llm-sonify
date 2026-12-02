| prompt | H nats | H ctl | unsure | accents | reach | reach>0.8 | drift | bands | flatness | rough | leap st | steps | >oct | chords | keys | stops (res.) | tok/s | notes/s | words/s | recalls | noise dB | echo dB | peak | true pk | RMS | silent | lim dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confident | 0.96 | 0.38 | 19% | 7 | 0.59 | 12% | 0.40 | 0.43 0.46 0.30 0.24 | 0.004 | 0.084 | 11.9 | 5% | 49% | - | - | - | - | - | - | - | -33.3 | -30.2 | -3.17 | -3.14 | -18.5 | 0 | 0.0 |
| madeup | 2.66 | 0.65 | 48% | 16 | 0.40 | 8% | 0.41 | 0.58 0.65 0.50 0.50 | 0.012 | 0.095 | 10.4 | 10% | 24% | - | - | - | - | - | - | - | -25.9 | -31.4 | -1.50 | -1.23 | -16.7 | 0 | -1.2 |
| recall | 1.73 | 0.55 | 38% | 7 | 0.41 | 20% | 0.51 | 0.53 0.58 0.66 0.45 | 0.007 | 0.092 | 13.6 | 10% | 48% | - | - | - | - | - | - | - | -29.3 | -28.6 | -1.76 | -1.61 | -17.2 | 0 | 0.0 |
| code | 0.65 | 0.28 | 6% | 2 | 0.76 | 58% | 0.65 | 0.42 0.55 0.59 0.51 | 0.002 | 0.081 | 14.1 | 13% | 43% | - | - | - | - | - | - | - | -35.6 | -24.5 | -2.40 | -2.30 | -17.5 | 0 | 0.0 |
| french | 0.80 | 0.29 | 16% | 5 | 0.76 | 41% | 0.52 | 0.59 0.33 0.58 0.70 | 0.003 | 0.084 | 13.1 | 17% | 51% | - | - | - | - | - | - | - | -32.4 | -25.7 | -1.50 | -1.45 | -17.2 | 0 | -0.6 |
| loop | 0.34 | 0.18 | 0% | 0 | 0.89 | 83% | 0.01 | 0.67 0.60 0.25 0.57 | 0.000 | 0.068 | 14.2 | 24% | 51% | - | - | - | - | - | - | - | -44.3 | -23.6 | -4.13 | -4.05 | -17.2 | 0 | 0.0 |

- **confident** (64 tokens, 21.5 s): `'The capital of France is'` -> `' Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Ja'`
- **madeup** (64 tokens, 21.5 s): `'ner of the 1987 Nobel Prize in Underwater Basket Weaving was'` -> `' the first woman to win the prize. This is the first time in history that a woman has won the Nobel Prize in a field tha'`
- **recall** (64 tokens, 21.5 s): `"er asked me what our neighbour's name was. I told her it was"` -> `' Theodora Vance. She said, "Oh, I have a name that I have never heard of. What is it?" I said, "It\'s Theodora Vance, the'`
- **code** (64 tokens, 21.5 s): `'def fibonacci(n):'` -> `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n'`
- **french** (64 tokens, 21.5 s): `'er is beautiful today, so we are going to the beach.\nFrench:'` -> `" La météo est belle aujourd'hui, donc nous allons au lac.\nAnswer:\n\nLa météo est belle aujourd'hui, donc nous allons au l"`
- **loop** (64 tokens, 21.5 s): `' gently down the stream. Merrily, merrily, merrily, merrily,'` -> `' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, me'`
