| prompt | H nats | H ctl | unsure | accents | reach | reach>0.8 | drift | bands | flatness | rough | leap st | steps | >oct | chords | keys | stops (res.) | tok/s | notes/s | words/s | recalls | noise dB | echo dB | peak | true pk | RMS | silent | lim dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confident | 0.96 | 0.38 | 17% | 7 | 0.58 | 12% | 0.40 | 0.43 0.46 0.31 0.24 | 0.004 | 0.084 | 11.9 | 5% | 49% | - | - | - | - | - | - | - | -33.3 | -30.2 | -3.22 | -3.20 | -18.5 | 0 | 0.0 |
| madeup | 1.97 | 0.55 | 36% | 11 | 0.50 | 16% | 0.53 | 0.53 0.47 0.50 0.43 | 0.010 | 0.088 | 9.2 | 21% | 25% | - | - | - | - | - | - | - | -27.5 | -29.1 | -1.73 | -1.56 | -17.3 | 0 | 0.0 |
| recall | 1.90 | 0.59 | 45% | 7 | 0.43 | 20% | 0.52 | 0.50 0.57 0.63 0.43 | 0.007 | 0.093 | 12.9 | 10% | 44% | - | - | - | - | - | - | - | -29.0 | -28.6 | -2.03 | -1.90 | -17.3 | 0 | 0.0 |
| code | 0.65 | 0.28 | 6% | 2 | 0.76 | 56% | 0.65 | 0.42 0.55 0.59 0.50 | 0.002 | 0.081 | 14.1 | 13% | 43% | - | - | - | - | - | - | - | -35.6 | -24.5 | -1.90 | -1.87 | -17.5 | 0 | 0.0 |
| french | 0.80 | 0.29 | 16% | 5 | 0.76 | 38% | 0.52 | 0.59 0.33 0.58 0.70 | 0.003 | 0.085 | 13.1 | 17% | 51% | - | - | - | - | - | - | - | -32.4 | -25.8 | -1.50 | -1.41 | -17.2 | 0 | -1.0 |
| loop | 0.35 | 0.18 | 0% | 0 | 0.89 | 83% | 0.01 | 0.67 0.61 0.26 0.57 | 0.000 | 0.069 | 14.2 | 24% | 51% | - | - | - | - | - | - | - | -43.8 | -23.5 | -3.94 | -3.92 | -17.2 | 0 | 0.0 |

- **confident** (64 tokens, 21.5 s): `'The capital of France is'` -> `' Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Ja'`
- **madeup** (64 tokens, 21.5 s): `'ner of the 1987 Nobel Prize in Underwater Basket Weaving was'` -> `' a woman named Lillian. She was the first woman to win the prize, and she was the first woman to win the prize in the 19'`
- **recall** (64 tokens, 21.5 s): `"er asked me what our neighbour's name was. I told her it was"` -> `' Theodora Vance. She said, "Oh, I have a name that I have never heard of. What is it?" I said, "It\'s Theodora Vance, the'`
- **code** (64 tokens, 21.5 s): `'def fibonacci(n):'` -> `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n'`
- **french** (64 tokens, 21.5 s): `'er is beautiful today, so we are going to the beach.\nFrench:'` -> `" La météo est belle aujourd'hui, donc nous allons au lac.\nAnswer:\n\nLa météo est belle aujourd'hui, donc nous allons au l"`
- **loop** (64 tokens, 21.5 s): `' gently down the stream. Merrily, merrily, merrily, merrily,'` -> `' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, me'`
