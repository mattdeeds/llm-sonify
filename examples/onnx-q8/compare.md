# q8 vs PyTorch fp32 (teacher-forced on the examples' tokens; controls against PyTorch's calibration)

| example | tokens | top-1 | KL | entropy | surprisal | drift | band0 | band1 | band2 | band3 | reach | far | attn_ent | note | chord | quotes | free diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confident | 64 | 1.00 | 0.001 | 0.005 | 0.005 | 0.004 | 0.002 | 0.005 | 0.006 | 0.002 | 0.004 | 0.001 | 0.003 | 1.00 | 1.00 | 8/8 (8) | - |
| madeup | 64 | 0.98 | 0.001 | 0.004 | 0.006 | 0.003 | 0.003 | 0.005 | 0.007 | 0.006 | 0.006 | 0.001 | 0.004 | 1.00 | 1.00 | 3/4 (3) | 0 |
| recall | 64 | 0.98 | 0.001 | 0.005 | 0.007 | 0.004 | 0.002 | 0.005 | 0.006 | 0.007 | 0.007 | 0.001 | 0.003 | 0.97 | 1.00 | 13/13 (13) | 47 |
| code | 64 | 1.00 | 0.000 | 0.004 | 0.005 | 0.002 | 0.003 | 0.005 | 0.004 | 0.007 | 0.004 | 0.001 | 0.002 | 1.00 | 1.00 | 5/5 (5) | - |
| french | 64 | 1.00 | 0.001 | 0.004 | 0.005 | 0.003 | 0.002 | 0.006 | 0.005 | 0.004 | 0.005 | 0.001 | 0.002 | 1.00 | 1.00 | 17/18 (17) | - |
| loop | 64 | 1.00 | 0.000 | 0.003 | 0.003 | 0.001 | 0.001 | 0.008 | 0.011 | 0.004 | 0.002 | 0.001 | 0.003 | 1.00 | 1.00 | 45/48 (47) | - |
| **mean** | | 0.99 | 0.001 | 0.004 | 0.005 | 0.003 | 0.002 | 0.006 | 0.007 | 0.005 | 0.005 | 0.001 | 0.003 | 0.99 | 1.00 | | |

Controls: mean |difference| over the generated tokens, in [0, 1]. Quotes: same / PyTorch's (the graph's). Free diff: first generated token that differs when it runs greedy on its own (- = same text).

Free-running text:

- confident: ' Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijin'
- madeup: ' a woman named Lillian. She was the first woman to win the prize, and she was the first woman to win'
- recall: ' Theodora Vance. She said, "Oh, I have a name that I have never heard of. What is it?" I said, "It\'s'
- code: '\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacc'
- french: " La météo est belle aujourd'hui, donc nous allons au lac.\nAnswer:\n\nLa météo est belle aujourd'hui, d"
- loop: ' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, '
