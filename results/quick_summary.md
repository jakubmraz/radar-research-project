# Experiment summary

Clip accuracy (%), mean ± standard deviation over seeds, training on 100% of the real clips. Wall columns train on the other two wall sessions; the pilot column trains on all three.

| Model | Training data | Test at 1.0 m | Test at 1.5 m | Test at 1.75 m | Test on pilot | Mean of wall tests |
|---|---|---|---|---|---|---|
| Baseline (features + logistic regression) | Real only | 50 ± 0 | 95 ± 0 | 50 ± 0 | 65 ± 0 | 65 |
| Baseline (features + logistic regression) | + both synthetic | 73 ± 0 | 90 ± 0 | 90 ± 0 | 65 ± 0 | 84 |
| Small CNN | Real only | 75 ± 0 | 100 ± 0 | 52 ± 0 | 88 ± 0 | 76 |
| Small CNN | + both synthetic | 87 ± 0 | 100 ± 0 | 98 ± 0 | 74 ± 0 | 95 |

28 runs, seeds 0. Chance is 25%.
