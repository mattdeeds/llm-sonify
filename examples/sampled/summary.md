| prompt | H nats | H ctl | unsure | accents | reach | reach>0.8 | drift | bands | flatness | rough | leap st | steps | >oct | chords | keys | stops (res.) | tok/s | notes/s | words/s | recalls | noise dB | echo dB | peak | true pk | RMS | silent | lim dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confident | 2.58 | 0.68 | 58% | 28 | 0.54 | 9% | 0.63 | 0.41 0.38 0.39 0.23 | 0.015 | 0.086 | 12.7 | 13% | 41% | - | - | - | - | - | - | - | -26.1 | -30.5 | -1.91 | -1.68 | -17.4 | 0 | 0.0 |
| madeup | 2.56 | 0.67 | 45% | 26 | 0.25 | 0% | 0.53 | 0.41 0.32 0.16 0.27 | 0.014 | 0.084 | 9.3 | 13% | 21% | - | - | - | - | - | - | - | -26.3 | -39.9 | -1.50 | -1.49 | -17.6 | 0 | -0.5 |
| recall | 2.08 | 0.62 | 52% | 23 | 0.57 | 22% | 0.49 | 0.47 0.44 0.50 0.47 | 0.009 | 0.098 | 11.1 | 19% | 40% | - | - | - | - | - | - | - | -28.1 | -27.3 | -1.51 | -1.43 | -17.1 | 0 | 0.0 |
| code | 0.57 | 0.26 | 2% | 7 | 0.74 | 55% | 0.62 | 0.41 0.59 0.59 0.56 | 0.002 | 0.086 | 13.6 | 13% | 46% | - | - | - | - | - | - | - | -36.9 | -24.5 | -2.22 | -2.22 | -17.5 | 0 | 0.0 |
| french | 1.78 | 0.55 | 34% | 20 | 0.49 | 22% | 0.58 | 0.39 0.37 0.49 0.55 | 0.008 | 0.089 | 14.2 | 13% | 44% | - | - | - | - | - | - | - | -28.9 | -28.4 | -1.50 | -1.16 | -17.2 | 0 | -0.4 |
| loop | 0.34 | 0.18 | 0% | 0 | 0.89 | 83% | 0.01 | 0.67 0.60 0.25 0.57 | 0.000 | 0.068 | 14.2 | 24% | 51% | - | - | - | - | - | - | - | -44.3 | -23.6 | -4.13 | -4.05 | -17.2 | 0 | 0.0 |

- **confident** (64 tokens, 21.5 s): `'The capital of France is'` -> `' Paris, and it is known that the country of ancient Rome was in a lot of treasure with the country of ancient Egypt. Wha'`
- **madeup** (64 tokens, 21.5 s): `'ner of the 1987 Nobel Prize in Underwater Basket Weaving was'` -> `' Helen K. von Neumann. The challenge is to find the minimum possible value of the product of the areas of the triangles,'`
- **recall** (64 tokens, 21.5 s): `"er asked me what our neighbour's name was. I told her it was"` -> `' Theodora. She said, "I like to find out about your life. What have you been doing?" I said, "I\'ve been working as a fer'`
- **code** (64 tokens, 21.5 s): `'def fibonacci(n):'` -> `'\n    if n == 0:\n        return 0\n    if n == 1:\n        return 1\n    return fibonacci(n-1) + fibonacci(n-2)\n\nprint(fibon'`
- **french** (64 tokens, 21.5 s): `'er is beautiful today, so we are going to the beach.\nFrench:'` -> `" Le vent est magnifique aujourd'hui, donc nous allons au海滩.\n\nAnswer:\nA\n\nSo, the answer is A.\nThe answer is A.\nThe answer"`
- **loop** (64 tokens, 21.5 s): `' gently down the stream. Merrily, merrily, merrily, merrily,'` -> `' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, me'`
