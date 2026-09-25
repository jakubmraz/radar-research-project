# Experiment summary

Clip accuracy (%), mean ± standard deviation over seeds, training on 100% of the real clips. Wall columns train on the other two wall sessions; the pilot column trains on all three.

| Model | Training data | Test at 1.0 m | Test at 1.5 m | Test at 1.75 m | Test on pilot | Mean of wall tests |
|---|---|---|---|---|---|---|
| Baseline (features + logistic regression) | Real only | 50 ± 0 | 95 ± 0 | 50 ± 0 | 65 ± 0 | 65 |
| Baseline (features + logistic regression) | + generic synthetic | 50 ± 0 | 75 ± 1 | 52 ± 1 | 65 ± 0 | 59 |
| Baseline (features + logistic regression) | + distance synthetic | 59 ± 9 | 91 ± 3 | 88 ± 5 | 72 ± 3 | 79 |
| Baseline (features + logistic regression) | + both synthetic | 69 ± 10 | 92 ± 2 | 84 ± 7 | 65 ± 0 | 82 |
| Small CNN | Real only | 84 ± 6 | 100 ± 0 | 52 ± 4 | 60 ± 24 | 79 |
| Small CNN | + generic synthetic | 87 ± 11 | 99 ± 1 | 56 ± 8 | 80 ± 4 | 81 |
| Small CNN | + distance synthetic | 97 ± 2 | 100 ± 0 | 97 ± 4 | 71 ± 15 | 98 |
| Small CNN | + both synthetic | 87 ± 8 | 91 ± 11 | 94 ± 4 | 76 ± 4 | 91 |

520 runs, seeds 0, 1, 2, 3, 4. Chance is 25%.
