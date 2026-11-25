# q4 vs PyTorch fp32 (teacher-forced on the examples' tokens; controls against PyTorch's calibration)

| example | tokens | top-1 | KL | entropy | surprisal | drift | band0 | band1 | band2 | band3 | reach | far | attn_ent | note | chord | quotes | free diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confident | 64 | 0.94 | 0.086 | 0.045 | 0.053 | 0.053 | 0.029 | 0.075 | 0.107 | 0.046 | 0.048 | 0.011 | 0.061 | 0.80 | 0.80 | 1/8 (5) | 1 |
| madeup | 64 | 0.75 | 0.164 | 0.047 | 0.061 | 0.045 | 0.042 | 0.050 | 0.065 | 0.049 | 0.061 | 0.017 | 0.042 | 0.95 | 0.72 | 4/4 (5) | 2 |
| recall | 64 | 0.80 | 0.185 | 0.055 | 0.079 | 0.065 | 0.029 | 0.067 | 0.105 | 0.086 | 0.069 | 0.012 | 0.028 | 0.89 | 0.98 | 6/13 (8) | 6 |
| code | 64 | 0.94 | 0.063 | 0.047 | 0.063 | 0.033 | 0.026 | 0.041 | 0.062 | 0.052 | 0.028 | 0.011 | 0.021 | 0.67 | 0.50 | 4/5 (5) | 41 |
| french | 64 | 0.89 | 0.099 | 0.054 | 0.062 | 0.043 | 0.040 | 0.080 | 0.088 | 0.044 | 0.043 | 0.012 | 0.022 | 0.91 | 0.94 | 15/18 (21) | 0 |
| loop | 64 | 1.00 | 0.017 | 0.030 | 0.020 | 0.004 | 0.042 | 0.047 | 0.052 | 0.042 | 0.025 | 0.011 | 0.029 | 0.95 | 1.00 | 22/48 (50) | - |
| **mean** | | 0.89 | 0.102 | 0.046 | 0.056 | 0.041 | 0.035 | 0.060 | 0.080 | 0.053 | 0.046 | 0.013 | 0.034 | 0.86 | 0.82 | | |

Controls: mean |difference| over the generated tokens, in [0, 1]. Quotes: same / PyTorch's (the graph's). Free diff: first generated token that differs when it runs greedy on its own (- = same text).

Free-running text:

- confident: ' Paris, and the capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is'
- madeup: ' the first to win the Nobel Prize in Underwater Basket Weaving. The Nobel Prize in Underwater Basket'
- recall: ' Theodora Vance. She asked me, "What do you think of her?" I said, "I think she\'s a good neighbour. '
- code: '\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacc'
- french: ' The weather is beautiful today, so we go to the beach.\nAnswer:\n\nA. The weather is beautiful today, '
- loop: ' merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, merrily, '
